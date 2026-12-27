/* OpenAI-compatible HTTP server: `runq model.bin -m server [-H host] [-P port] [-A api_key]`.
 *
 *   GET  /health, /v1/models
 *   POST /v1/chat/completions   messages (system / developer / user / assistant with tool_calls /
 *                               tool), tools, tool_choice "none", temperature, top_p, seed,
 *                               max_tokens / max_completion_tokens, stop, stream (SSE),
 *                               stream_options.include_usage, reasoning_effort /
 *                               chat_template_kwargs.enable_thinking (Qwen3.5 / 3.8)
 *
 * One request at a time: a request already uses every core, so the others wait in the listen queue.
 * The KV cache is kept between requests and the longest common token prefix is reused, so a
 * multi-turn conversation only pays for the new messages. A hybrid model (recurrent state that can
 * not be rewound) reuses the state saved at the end of the previous prompt.
 * Tool calls are returned to the client, which runs them (the -f sandbox is a CLI chat feature). */

#include <arpa/inet.h>
#include <dirent.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#define SRV_MAX_BODY (64 << 20)

static long SRV_STARTED, SRV_REQUESTS, SRV_PROMPT_TOKENS, SRV_COMPLETION_TOKENS, SRV_CACHE_TOKENS;
static void srv_respond(int fd, int code, const char *ctype, const char *body);
static void srv_error(int fd, int code, const char *type, const char *msg);
static long SRV_PREF_HITS, SRV_BLK_HIT_TOKENS, SRV_EVICTIONS;
static double SRV_TTFT_MS, SRV_GEN_MS; static long SRV_GEN_TOK;
static long SRV_TTFT_HIST[8], SRV_ITL_HIST[8]; // buckets: ttft 10/25/50/100/250/500/1000ms, itl 1/2/5/10/25/50/100ms
static int srv_hist_bucket(double v, const double *bounds) { int i = 0; while (i < 7 && v >= bounds[i]) i++; return i; }
static void srv_trace(const char *ev, const char *id, int n, long ms) {
  if (!getenv("RUNQ_TRACE")) return;
  fprintf(stderr, "{\"ts\":%ld,\"event\":\"%s\",\"session\":\"%s\",\"tokens\":%d,\"ms\":%ld}\n",
          (long)time(NULL), ev, id ? id : "", n, ms);
}
static int srv_tito(int fd, Tokenizer *tk, const char *method, const char *path, const char *body) {
  int is_tok = !strcmp(path, "/tokenize") || !strcmp(path, "/v1/tokenize");
  int is_det = !strcmp(path, "/detokenize") || !strcmp(path, "/v1/detokenize");
  if (!is_tok && !is_det) return 0;
  if (strcmp(method, "POST")) { srv_error(fd, 405, "invalid_request_error", "POST required"); return 1; }
  JNode *req = json_parse(body, NULL);
  if (!req || req->type != J_OBJ) { json_free(req); srv_error(fd, 400, "invalid_request_error", "JSON object body required"); return 1; }
  if (is_tok) {
    JNode *t = json_get(req, "text");
    if (!t || t->type != J_STR) { json_free(req); srv_error(fd, 400, "invalid_request_error", "missing text string"); return 1; }
    size_t cap = strlen(t->str) + 8;
    int *ids = malloc(cap * sizeof(int));
    int n = 0;
    if (!ids) { json_free(req); srv_error(fd, 500, "server_error", "out of memory"); return 1; }
    encode(tk, t->str, 0, 0, ids, &n);
    SBuf b = {0};
    sb_puts(&b, "{\"tokens\":[");
    for (int i = 0; i < n; i++) { char num[32]; snprintf(num, sizeof num, "%s%d", i ? "," : "", ids[i]); sb_puts(&b, num); }
    sb_puts(&b, "]}");
    srv_respond(fd, 200, "application/json", b.buf);
    free(b.buf); free(ids); json_free(req);
    return 1;
  }
  JNode *a = json_get(req, "tokens");
  if (!a || a->type != J_ARR) { json_free(req); srv_error(fd, 400, "invalid_request_error", "missing tokens array"); return 1; }
  SBuf text = {0}; sb_puts(&text, "");
  int prev = -1, bad = 0;
  for (JNode *it = a->child; it; it = it->next) {
    if (it->type != J_NUM) { bad = 1; break; }
    int id = atoi(it->str);
    if (id < 0 || id >= tk->vocab_size) { bad = 1; break; }
    char *piece = decode(tk, prev, id);
    if (piece) sb_puts(&text, piece);
    prev = id;
  }
  if (bad) { free(text.buf); json_free(req); srv_error(fd, 400, "invalid_request_error", "invalid token id"); return 1; }
  SBuf out = {0}; sb_puts(&out, "{\"text\":"); json_write_string(&out, text.buf ? text.buf : ""); sb_puts(&out, "}");
  srv_respond(fd, 200, "application/json", out.buf);
  free(out.buf); free(text.buf); json_free(req);
  return 1;
}
static void srv_log_json(const char *ev, const char *id, int np, int cached, int gen, long pre_ms, long ttft_ms,
                         const char *finish, int stream, int failed, double pre_tps, double gen_tps) {
  if (!getenv("RUNQ_LOG_JSON")) return;
  fprintf(stderr, "{\"ts\":%ld,\"event\":\"%s\",\"session\":\"%s\",\"prompt_tokens\":%d,\"cached_tokens\":%d,"
                  "\"completion_tokens\":%d,\"prefill_ms\":%ld,\"ttft_ms\":%ld,\"finish\":\"%s\","
                  "\"stream\":%s,\"failed\":%s,\"prefill_tps\":%.1f,\"decode_tps\":%.1f}\n",
          (long)time(NULL), ev, id ? id : "", np, cached, gen, pre_ms, ttft_ms, finish ? finish : "",
          stream ? "true" : "false", failed ? "true" : "false", pre_tps, gen_tps);
}
static void srv_metrics_record(long ttft_ms, double decode_ms, int gen) {
  static const double tb[7] = {10, 25, 50, 100, 250, 500, 1000};
  static const double ib[7] = {1, 2, 5, 10, 25, 50, 100};
  SRV_TTFT_MS += ttft_ms > 0 ? ttft_ms : 0;
  if (decode_ms > 0) SRV_GEN_MS += decode_ms;
  if (gen > 0) SRV_GEN_TOK += gen;
  SRV_TTFT_HIST[srv_hist_bucket((double)ttft_ms, tb)]++;
  if (gen > 0) SRV_ITL_HIST[srv_hist_bucket(decode_ms / gen, ib)]++;
}
static volatile sig_atomic_t SRV_STOP;
static int SRV_LS = -1;
static void srv_stop_handler(int sig) {
  (void)sig;
  SRV_STOP = 1;
  if (SRV_LS >= 0) shutdown(SRV_LS, SHUT_RDWR);
  if (SRV_LS >= 0) close(SRV_LS);
  SRV_LS = -1;
}
static void srv_install_stop(void) {
  struct sigaction sa = {0};
  sa.sa_handler = srv_stop_handler;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
}

typedef struct {
  int fd, failed;
  int stream;
  SBuf content, reasoning;
  size_t sent_c, sent_r;     // bytes already streamed
  char **stops;
  int n_stops;
  size_t max_stop;
  int stop_hit;
  char id[48];
  long created;
  long t_first;              // time of the first generated token (TTFT); 0 = none yet
  volatile int *hb_stop;     // SSE keep-alive during prefill: cleared on the first content chunk
} SrvReq;

static void srv_write(SrvReq *r, const char *s, size_t n) {
  while (!r->failed && n > 0) {
    ssize_t w = send(r->fd, s, n, MSG_NOSIGNAL);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      r->failed = 1; // client gone: stop generating
      if (g_sink) g_sink->stop = 1;
      return;
    }
    s += w;
    n -= (size_t)w;
  }
}

static void srv_respond(int fd, int code, const char *ctype, const char *body) {
  const char *st = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 404 ? "Not Found"
                 : code == 413 ? "Payload Too Large" : "Internal Server Error";
  char hdr[512];
  int hl = snprintf(hdr, sizeof hdr,
                    "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nAccess-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n", code, st, ctype, strlen(body));
  SrvReq r = {.fd = fd};
  srv_write(&r, hdr, hl);
  srv_write(&r, body, strlen(body));
}

static void srv_error(int fd, int code, const char *type, const char *msg) {
  SBuf b = {0};
  sb_puts(&b, "{\"error\": {\"message\": ");
  json_write_string(&b, msg);
  sb_puts(&b, ", \"type\": ");
  json_write_string(&b, type);
  sb_puts(&b, ", \"code\": null}}");
  srv_respond(fd, code, "application/json", b.buf);
  free(b.buf);
}

// length of the longest prefix of s[0..n) that does not end inside a UTF-8 sequence
static size_t utf8_whole(const char *s, size_t n) {
  size_t i = n;
  int back = 0;
  while (i > 0 && back < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { i--; back++; }
  if (i == 0) return n;
  unsigned char c = (unsigned char)s[i - 1];
  size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
  return (i - 1) + need <= n ? n : i - 1;
}

// replace bytes that are not part of a valid UTF-8 sequence with '?' (JSON must be valid UTF-8)
static void utf8_clean(char *s) {
  unsigned char *p = (unsigned char *)s;
  while (*p) {
    int n = *p < 0x80 ? 1 : (*p & 0xE0) == 0xC0 && *p >= 0xC2 ? 2 : (*p & 0xF0) == 0xE0 ? 3 : (*p & 0xF8) == 0xF0 && *p <= 0xF4 ? 4 : 0;
    int k = 1;
    while (k < n && (p[k] & 0xC0) == 0x80) k++;
    if (n == 0 || k < n) { *p++ = '?'; continue; }
    p += n;
  }
}

static void srv_chunk_head(SrvReq *r, SBuf *b) {
  sb_puts(b, "data: {\"id\": \"");
  sb_puts(b, r->id);
  char t[160];
  snprintf(t, sizeof t, "\", \"object\": \"chat.completion.chunk\", \"created\": %ld, \"model\": ", r->created);
  sb_puts(b, t);
  json_write_string(b, SRV_MODEL);
}

// stream the not yet sent part of the content (which = 0) or the reasoning (1)
static void srv_flush(SrvReq *r, int which, int final) {
  SBuf *src = which ? &r->reasoning : &r->content;
  size_t *sent = which ? &r->sent_r : &r->sent_c;
  if (!src->buf) return;
  size_t lim = src->len;
  if (!final) {
    if (!which && r->n_stops) lim = lim > r->max_stop - 1 ? lim - (r->max_stop - 1) : 0; // may still become a stop string
    lim = utf8_whole(src->buf, lim);
  }
  if (lim <= *sent) return;
  char *part = strndup(src->buf + *sent, lim - *sent);
  utf8_clean(part);
  SBuf b = {0};
  srv_chunk_head(r, &b);
  sb_puts(&b, ", \"choices\": [{\"index\": 0, \"delta\": {");
  sb_puts(&b, which ? "\"reasoning_content\": " : "\"content\": ");
  json_write_string(&b, part);
  sb_puts(&b, "}, \"finish_reason\": null}]}\n\n");
  srv_write(r, b.buf, b.len);
  free(b.buf);
  free(part);
  *sent = lim;
  if (r->hb_stop) { *r->hb_stop = 1; r->hb_stop = NULL; } // the stream flows: stop the keep-alive
}

// SSE comment lines while the prompt is being processed, so a client does not time out on a
// silent connection (prefill of a long prompt can take a minute); harmless per the SSE spec.
typedef struct {
  int fd;
  volatile int *stop, *failed;
  volatile int *abort; // set on a failed send (the caller's prefill must stop), or NULL
} SrvHb;
// sleep up to ms, but wake early when the request stops: pthread_join() must not wait out the
// whole keep-alive interval after every prefill (that added a fixed ~2 s to every streaming turn)
static int srv_hb_nap(volatile int *stop, int ms) {
  for (int i = 0; i < ms / 10; i++) {
    if (*stop) return 1;
    struct timespec ts = {0, 10 * 1000 * 1000};
    nanosleep(&ts, NULL);
  }
  return *stop != 0;
}
static void *srv_heartbeat(void *arg) {
  SrvHb *hb = arg;
  while (!srv_hb_nap(hb->stop, 2000)) {
    if (send(hb->fd, ": keep-alive\n\n", 14, MSG_NOSIGNAL) != 14) {
      *hb->failed = 1;
      if (hb->abort) {
        *hb->abort = 1; // stop the prefill: the client is gone
        if (g_sink) g_sink->stop = 1;
      }
      break;
    }
  }
  return NULL;
}

static void srv_text(void *ctx, const char *s, int reasoning) {
  SrvReq *r = ctx;
  if (!r->t_first && s && *s) r->t_first = time_in_ms();
  if (reasoning) {
    sb_puts(&r->reasoning, s);
    if (r->stream) srv_flush(r, 1, 0);
    return;
  }
  size_t from = r->content.len;
  sb_puts(&r->content, s);
  for (int i = 0; i < r->n_stops; i++) { // a stop string ends the reply and is not part of it
    size_t ls = strlen(r->stops[i]);
    size_t st = from >= ls ? from - ls + 1 : 0;
    char *hit = strstr(r->content.buf + st, r->stops[i]);
    if (hit) {
      r->content.len = hit - r->content.buf;
      r->content.buf[r->content.len] = '\0';
      r->stop_hit = 1;
      g_sink->stop = 1;
      break;
    }
  }
  if (r->stream) srv_flush(r, 0, 0);
}

// text of a message "content": a string, null or an array of {"type": "text", "text": ...} parts
static int msg_text(JNode *c, SBuf *out) {
  sb_puts(out, "");
  if (!c || c->type == J_NULL) return 1;
  if (c->type == J_STR) { sb_puts(out, c->str); return 1; }
  if (c->type != J_ARR) return 0;
  for (JNode *p = c->child; p; p = p->next) {
    JNode *ty = json_get(p, "type"), *tx = json_get(p, "text");
    if (!ty || ty->type != J_STR || strcmp(ty->str, "text") || !tx || tx->type != J_STR) return 0;
    sb_puts(out, tx->str);
  }
  return 1;
}

static JNode *jdup(JNode *n) { // deep copy (key not kept)
  SBuf b = {0};
  json_write(&b, n, -1, 0);
  JNode *c = json_parse(b.buf, NULL);
  free(b.buf);
  return c;
}

// arguments of an OpenAI tool call (a JSON string, sometimes an object) as an object
static JNode *call_args(JNode *fn) {
  JNode *a = json_get(fn, "arguments");
  JNode *o = NULL;
  if (a && a->type == J_STR) o = json_parse(a->str, NULL);
  else if (a && a->type == J_OBJ) o = jdup(a);
  if (!o || o->type != J_OBJ) { json_free(o); o = calloc(1, sizeof(JNode)); o->type = J_OBJ; }
  return o;
}

// an assistant message's tool calls in the model's own format
static void render_calls(SBuf *b, JNode *calls, int had_text) {
  int i = 0;
  for (JNode *c = calls->child; c; c = c->next, i++) {
    JNode *fn = json_get(c, "function"), *name = fn ? json_get(fn, "name") : NULL;
    if (!name || name->type != J_STR) continue;
    JNode *args = call_args(fn);
    if (ARCH == ARCH_GLM5) { // calls follow the text directly, one after the other
      sb_puts(b, "<tool_call>");
      sb_puts(b, name->str);
      for (JNode *p = args->child; p; p = p->next) {
        sb_puts(b, "<arg_key>");
        sb_puts(b, p->key);
        sb_puts(b, "</arg_key><arg_value>");
        char *v = arg_to_string(p);
        sb_puts(b, v);
        free(v);
        sb_puts(b, "</arg_value>");
      }
      sb_puts(b, "</tool_call>");
    } else if (ARCH == ARCH_QWEN35) {
      sb_puts(b, i == 0 ? (had_text ? "\n\n" : "") : "\n");
      sb_puts(b, "<tool_call>\n<function=");
      sb_puts(b, name->str);
      sb_puts(b, ">\n");
      for (JNode *p = args->child; p; p = p->next) {
        sb_puts(b, "<parameter=");
        sb_puts(b, p->key);
        sb_puts(b, ">\n");
        char *v = arg_to_string(p);
        sb_puts(b, v);
        free(v);
        sb_puts(b, "\n</parameter>\n");
      }
      sb_puts(b, "</function>\n</tool_call>");
    } else if (ARCH >= ARCH_QWEN2) {
      sb_puts(b, i == 0 ? (had_text ? "\n" : "") : "\n");
      sb_puts(b, "<tool_call>\n{\"name\": ");
      json_write_string(b, name->str);
      sb_puts(b, ", \"arguments\": ");
      json_write(b, args, -1, 0);
      sb_puts(b, "}\n</tool_call>");
    } else { // Llama 3.1: the message is the JSON call
      sb_puts(b, "{\"name\": ");
      json_write_string(b, name->str);
      sb_puts(b, ", \"parameters\": ");
      json_write(b, args, -1, 0);
      sb_puts(b, "}");
    }
    json_free(args);
  }
}

// the whole conversation as prompt tokens, ending with the assistant header. -1 + err on bad input.
// *sys_out (optional) receives the length of the system prefix (tools + system text): identical
// across the sessions of agent clients, so the server reuses its KV / state (see srv_chat).
static int render_chat(Tokenizer *tk, JNode *messages, int *out, char *err, size_t errlen, int *sys_out) {
  SBuf sys = {0}, t = {0};
  sb_puts(&sys, "");
  for (JNode *m = messages->child; m; m = m->next) { // every system / developer message goes first
    JNode *role = json_get(m, "role");
    if (!role || role->type != J_STR) { snprintf(err, errlen, "every message needs a role"); free(sys.buf); return -1; }
    if (strcmp(role->str, "system") && strcmp(role->str, "developer")) continue;
    if (!msg_text(json_get(m, "content"), &t)) { snprintf(err, errlen, "only text content is supported"); free(sys.buf); free(t.buf); return -1; }
    if (sys.len) sb_puts(&sys, "\n\n");
    sb_puts(&sys, t.buf);
    t.len = 0;
  }
  char *st = sys.buf; // the templates trim the system message
  while (*st && isspace((unsigned char)*st)) st++;
  size_t sl = strlen(st);
  while (sl > 0 && isspace((unsigned char)st[sl - 1])) st[--sl] = '\0';
  int n = build_system(tk, st, out, 0);
  if (sys_out) *sys_out = n;
  free(sys.buf);
  const int glm = ARCH == ARCH_GLM5, qwen = ARCH_IS_QWEN;
  int in_tools = 0; // Qwen: consecutive tool messages share one user message (GLM: one <|observation|>)
  for (JNode *m = messages->child; m; m = m->next) {
    const char *role = json_get(m, "role")->str;
    if (!strcmp(role, "system") || !strcmp(role, "developer")) continue;
    int is_tool = !strcmp(role, "tool") || !strcmp(role, "function");
    if (in_tools && !is_tool) { if (qwen) n = push_tpl(tk, "<|im_end|>\n", out, n); in_tools = 0; }
    t.len = 0;
    if (!msg_text(json_get(m, "content"), &t)) { snprintf(err, errlen, "only text content is supported"); free(t.buf); return -1; }
    if (!strcmp(role, "user")) {
      n = push_tpl(tk, glm ? "<|user|>" : qwen ? "<|im_start|>user\n" : "<|start_header_id|>user<|end_header_id|>\n\n", out, n);
      n = push_text(tk, t.buf, out, n);
      n = push_tpl(tk, glm ? "" : qwen ? "<|im_end|>\n" : "<|eot_id|>", out, n);
    } else if (is_tool) {
      if (glm) {
        if (!in_tools) n = push_tpl(tk, "<|observation|>", out, n);
        in_tools = 1;
        n = push_tpl(tk, "<tool_response>", out, n);
        n = push_text(tk, t.buf, out, n);
        n = push_tpl(tk, "</tool_response>", out, n);
      } else if (qwen) {
        if (!in_tools) n = push_tpl(tk, "<|im_start|>user", out, n);
        in_tools = 1;
        n = push_tpl(tk, "\n<tool_response>\n", out, n);
        n = push_text(tk, t.buf, out, n);
        n = push_tpl(tk, "\n</tool_response>", out, n);
      } else {
        n = push_tpl(tk, "<|start_header_id|>ipython<|end_header_id|>\n\n", out, n);
        n = push_text(tk, t.buf, out, n);
        n = push_tpl(tk, "<|eot_id|>", out, n);
      }
    } else if (!strcmp(role, "assistant")) {
      JNode *calls = json_get(m, "tool_calls");
      int has_calls = calls && calls->type == J_ARR && calls->child;
      if (!qwen && !glm && has_calls) { // Llama 3.1: one call per message
        for (JNode *c = calls->child; c; c = c->next) {
          JNode one = {.type = J_ARR, .child = c};
          JNode *nx = c->next;
          c->next = NULL;
          SBuf cb = {0};
          sb_puts(&cb, "");
          render_calls(&cb, &one, 0);
          c->next = nx;
          n = push_tpl(tk, "<|start_header_id|>assistant<|end_header_id|>\n\n", out, n);
          n = push_text(tk, cb.buf, out, n);
          n = push_tpl(tk, "<|eot_id|>", out, n);
          free(cb.buf);
        }
        continue;
      }
      n = push_tpl(tk, glm ? "<|assistant|>" : qwen ? "<|im_start|>assistant\n" : "<|start_header_id|>assistant<|end_header_id|>\n\n", out, n);
      if (glm) { // reasoning is kept in the history (clear_thinking = false)
        JNode *rc = json_get(m, "reasoning_content");
        n = push_tpl(tk, "<think>", out, n);
        if (rc && rc->type == J_STR) n = push_text(tk, rc->str, out, n);
        n = push_tpl(tk, "</think>", out, n);
        char *c = t.buf; // the template strips the content
        while (*c && isspace((unsigned char)*c)) c++;
        size_t cl = strlen(c);
        while (cl > 0 && isspace((unsigned char)c[cl - 1])) c[--cl] = '\0';
        memmove(t.buf, c, cl + 1);
        t.len = cl;
      } else if (ARCH == ARCH_QWEN35) { // the same think block the generation prompt opens
        JNode *rc = json_get(m, "reasoning_content");
        if (THINK && rc && rc->type == J_STR) {
          n = push_tpl(tk, "<think>\n", out, n);
          n = push_text(tk, rc->str, out, n);
          n = push_tpl(tk, "</think>\n\n", out, n);
        } else {
          n = push_tpl(tk, "<think>\n\n</think>\n\n", out, n);
        }
      }
      n = push_text(tk, t.buf, out, n);
      if (has_calls) { // template text: <tool_call> is a special token
        SBuf cb = {0};
        sb_puts(&cb, "");
        render_calls(&cb, calls, t.len > 0);
        n = push_tpl(tk, cb.buf, out, n);
        free(cb.buf);
      }
      n = push_tpl(tk, end_text(), out, n);
      n = push_tpl(tk, after_end(), out, n);
    } else {
      snprintf(err, errlen, "unknown role: %s", role);
      free(t.buf);
      return -1;
    }
  }
  if (in_tools && qwen) n = push_tpl(tk, "<|im_end|>\n", out, n);
  free(t.buf);
  if (glm) {
    n = push_tpl(tk, "<|assistant|>", out, n);
    n = push_tpl(tk, think_open(), out, n);
  } else if (qwen) {
    n = push_tpl(tk, "<|im_start|>assistant\n", out, n);
    if (ARCH == ARCH_QWEN35) n = push_tpl(tk, think_open(), out, n);
  } else {
    n = push_tpl(tk, "<|start_header_id|>assistant<|end_header_id|>\n\n", out, n);
  }
  return n;
}

// {"tools": [{name, description, parameters}, ...]} from the request's OpenAI tool list
static int request_tools(JNode *tools, Tools *out) {
  memset(out, 0, sizeof(*out));
  if (!tools || tools->type != J_ARR || !tools->child) return 0;
  JNode *root = calloc(1, sizeof(JNode)), *arr = calloc(1, sizeof(JNode));
  root->type = J_OBJ;
  arr->type = J_ARR;
  arr->key = strdup("tools");
  root->child = arr;
  JNode **tail = &arr->child;
  for (JNode *t = tools->child; t; t = t->next) {
    JNode *fn = json_get(t, "function");
    if (!fn) fn = t; // also accept a bare {name, description, parameters}
    JNode *name = json_get(fn, "name");
    if (fn->type != J_OBJ || !name || name->type != J_STR) continue;
    JNode *c = jdup(fn);
    *tail = c;
    tail = &c->next;
  }
  out->root = root;
  return arr->child != NULL;
}

// an in-memory model-state snapshot for tokens [0..n): the position-indexed cache region plus, for
// recurrent models, the recurrent state. Sessions keep one (so swapping the model between sessions
// is a memcpy, and the throttled on-disk dump stays just persistence); system-prefix slots own one
// each (so several prefixes coexist no matter what the physical caches currently hold).
typedef struct {
  int n;           // tokens covered (0: none)
  uint8_t *region; // sess_region_bytes(model, n, kv_type)
  float *S, *conv; // recurrent models: lin_S / conv_state at n
} SrvSnap;

// fill the snapshot from the model state (it must stand at n); allocates/grows the buffers
static int srv_snap_take(Transformer *tr, SrvSnap *sp, int n) {
  const Config *p = &tr->config;
  size_t rb = sess_region_bytes(p, n, tr->state.kv_type);
  if (sp->n < n || !sp->region) {
    free(sp->region);
    sp->region = malloc(rb);
  }
  if (!sp->region) { sp->n = 0; return 0; }
  sess_region_save(tr, n, sp->region);
  if (RECURRENT(p)) {
    size_t sf = hyb_state_floats(p) * sizeof(float), cf = hyb_conv_floats(p) * sizeof(float);
    if (!sp->S) {
      sp->S = malloc(sf);
      sp->conv = malloc(cf);
    }
    if (!sp->S) { sp->n = 0; return 0; }
    memcpy(sp->S, tr->state.lin_S, sf);
    memcpy(sp->conv, tr->state.conv_state, cf);
  }
  sp->n = n;
  return 1;
}
// restore the model state from the snapshot: afterwards the state stands at sp->n
static void srv_snap_load(Transformer *tr, const SrvSnap *sp) {
  const Config *p = &tr->config;
  sess_region_load(tr, sp->n, sp->region);
  if (RECURRENT(p)) {
    memcpy(tr->state.lin_S, sp->S, hyb_state_floats(p) * sizeof(float));
    memcpy(tr->state.conv_state, sp->conv, hyb_conv_floats(p) * sizeof(float));
    tr->state.next_pos = sp->n;
  }
}
static void srv_snap_free(SrvSnap *sp) {
  free(sp->region);
  free(sp->S);
  free(sp->conv);
  memset(sp, 0, sizeof *sp);
}

// A named conversation: the rendered token history (tok[0..n)) whose KV / state is valid in the
// model. The session whose state currently sits in the model is "live"; any other session is
// swapped in from its snapshot (memory, else the on-disk dump) on demand. "default" is the
// anonymous session.
// Recurrent models: a per-session copy of the state at the end of the prompt (one token before the
// assistant reply). A retry/regenerate can resume there instead of re-processing the user turn; the
// token hash guards against a stale slot after a history edit. The KV region is not copied: the
// model's position-indexed cache can be rewound, only lin_S/conv_state cannot.
typedef struct {
  int pos;
  unsigned hash;
  long last_use;
  float *S, *conv;
} SrvTurn;

typedef struct {
  char id[72];
  int *tok;
  int n, cap;
  int live; // the model state matches tok[0..n)
  long last_dump; // throttling: the on-disk state dump is expensive on a big session
  int dumped_n;
  long last_use;
  SrvSnap snap; // in-memory state snapshot for a fast swap-back (n == this->n when fresh)
  SrvTurn turn; // recurrent: prompt-end state for retries/regenerates
  KVCache kv;   // dense batched path: this session's own KV cache
  float *hyb_S, *hyb_conv; // batched hybrid path: per-session recurrent/conv state
  int kv_ready;
  int kv_n;     // tokens represented in kv (0: not resident)
  int kv_disk_checked; // the on-disk dump was already tried for this cache
  int busy;     // a batched request is decoding this session
} SrvSession;

#define SRV_MAX_SESS 64
static SrvSession g_sessions[SRV_MAX_SESS];
static int g_nsessions;
static SrvSession *g_live;
static SrvSession *g_pending_dump; // set by srv_chat, written to disk after the connection closes
static SrvSession g_fallback; // registry full / persistence off: one anonymous in-memory session

static void srv_metrics_json(SBuf *b, int active, int queued) {
  sb_puts(b, "{\"uptime_s\":");
  char t[256];
  snprintf(t, sizeof t, "%ld", (long)(time(NULL) - SRV_STARTED));
  sb_puts(b, t);
  snprintf(t, sizeof t, ",\"requests\":%ld,\"prompt_tokens\":%ld,\"completion_tokens\":%ld,\"cached_tokens\":%ld",
           SRV_REQUESTS, SRV_PROMPT_TOKENS, SRV_COMPLETION_TOKENS, SRV_CACHE_TOKENS);
  sb_puts(b, t);
  snprintf(t, sizeof t, ",\"sessions\":%d,\"active\":%d,\"queued\":%d,\"pref_hits\":%ld,\"blk_hit_tokens\":%ld,\"evictions\":%ld"
           ",\"ttft_ms_avg\":%.1f,\"itl_ms_avg\":%.2f,\"spec_drafted\":%ld,\"spec_accepted\":%ld",
           g_nsessions, active, queued, SRV_PREF_HITS, SRV_BLK_HIT_TOKENS, SRV_EVICTIONS,
           SRV_REQUESTS ? SRV_TTFT_MS / SRV_REQUESTS : 0.0,
           SRV_GEN_TOK ? SRV_GEN_MS / SRV_GEN_TOK : 0.0, SPEC_DRAFTED, SPEC_ACCEPTED);
  sb_puts(b, t);
  snprintf(t, sizeof t, ",\"ttft_hist\":[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld],\"itl_hist\":[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld]}",
           SRV_TTFT_HIST[0], SRV_TTFT_HIST[1], SRV_TTFT_HIST[2], SRV_TTFT_HIST[3], SRV_TTFT_HIST[4], SRV_TTFT_HIST[5], SRV_TTFT_HIST[6], SRV_TTFT_HIST[7],
           SRV_ITL_HIST[0], SRV_ITL_HIST[1], SRV_ITL_HIST[2], SRV_ITL_HIST[3], SRV_ITL_HIST[4], SRV_ITL_HIST[5], SRV_ITL_HIST[6], SRV_ITL_HIST[7]);
  sb_puts(b, t);
}

// cap the total in-memory snapshot bytes: free the least recently used snapshots (never keep1/2)
#define SRV_SNAP_BUDGET ((size_t)24 << 30)
static void srv_snap_budget(Transformer *tr, SrvSession *keep1, SrvSession *keep2) {
  const Config *p = &tr->config;
  for (;;) {
    size_t total = 0;
    SrvSession *old = NULL;
    for (int i = 0; i < g_nsessions; i++) {
      SrvSession *s = &g_sessions[i];
      if (s->snap.n > 0) {
        total += sess_region_bytes(p, s->snap.n, tr->state.kv_type);
        if (RECURRENT(p)) total += (hyb_state_floats(p) + hyb_conv_floats(p)) * sizeof(float);
        if (s != keep1 && s != keep2 && (!old || s->last_use < old->last_use)) old = s;
      }
    }
    if (total <= SRV_SNAP_BUDGET || !old) return;
    srv_snap_free(&old->snap);
  }
}

// Agent clients (opencode and the like) send the same fat system prompt (tools + instructions) in
// every session. Its tokens are the prefix of every rendered prompt, so the full model state at its
// end is captured once and restored for any session that shares it: the first request of a new
// session then only processes its own tail instead of the whole system prompt. Slots own their
// state copies, so they coexist regardless of what the physical caches currently hold.
#define SRV_MAX_SYS 8
#define SRV_SYS_MIN 2048 // shorter prefixes do not take a slot: a title request must not evict an agent preamble
typedef struct {
  int n;        // prefix length in tokens (0: empty slot)
  int *tok;     // the rendered prefix tokens
  SrvSnap snap; // the full state at n (valid when snap.n == n)
} SrvSys;
static SrvSys g_sys[SRV_MAX_SYS];
static int g_sys_next; // circular hand for eviction

// the slot whose tokens match P[0..sys_len) with a complete state, or NULL
static SrvSys *srv_sys_find(const int *P, int sys_len) {
  for (int i = 0; i < SRV_MAX_SYS; i++)
    if (g_sys[i].n == sys_len && g_sys[i].snap.n == sys_len && g_sys[i].tok &&
        !memcmp(P, g_sys[i].tok, (size_t)sys_len * sizeof(int)))
      return &g_sys[i];
  return NULL;
}
// a slot for a new prefix: an empty one, else the circular victim
static SrvSys *srv_sys_slot(void) {
  for (int i = 0; i < SRV_MAX_SYS; i++)
    if (g_sys[i].n == 0) return &g_sys[i];
  SrvSys *v = &g_sys[g_sys_next];
  g_sys_next = (g_sys_next + 1) % SRV_MAX_SYS;
  return v;
}
static void srv_sys_restore(Transformer *tr, SrvSys *slot, const SrvSession *S) {
  long t = time_in_ms();
  srv_snap_load(tr, &slot->snap);
  fprintf(stderr, "[server] session %s: restored the %d-token system prefix in %ld ms\n", S->id, slot->n,
          time_in_ms() - t);
}
// file name identity of a prefix: FNV-1a over its tokens
static unsigned srv_tok_hash(const int *tok, int n) {
  unsigned h = 2166136261u;
  for (int i = 0; i < n; i++) {
    h ^= (unsigned)tok[i];
    h *= 16777619u;
  }
  return h;
}

/* Shared prefix cache: completed prompt prefixes (n = np - 1 tokens, so the last prompt token is
 * fed to obtain logits) as full model-state snapshots, reused by any session whose prompt starts
 * with the same tokens. This generalizes the exact-system-prefix slots to arbitrary shared prompt
 * prefixes (retries, forked sessions, repeated long prompts); LRU eviction is bounded by bytes. */
#define SRV_MAX_PREF 4
static size_t SRV_PREF_BUDGET = (size_t)8 << 30;
typedef struct {
  int n;
  long last_use;
  int *tok;
  SrvSnap snap;
  char path[1280];
} SrvPref;
static SrvPref g_pref[SRV_MAX_PREF];
static void srv_pref_reset(SrvPref *e) {
  if (e->path[0]) unlink(e->path);
  free(e->tok);
  srv_snap_free(&e->snap);
  memset(e, 0, sizeof *e);
}
static size_t srv_pref_bytes(const Transformer *tr, const SrvPref *e) {
  const Config *p = &tr->config;
  size_t b = (size_t)e->n * sizeof(int) + sess_region_bytes(p, e->n, tr->state.kv_type);
  if (RECURRENT(p)) b += (hyb_state_floats(p) + hyb_conv_floats(p)) * sizeof(float);
  return b;
}
static SrvPref *srv_pref_find(const int *P, int np) {
  SrvPref *best = NULL;
  for (int i = 0; i < SRV_MAX_PREF; i++) {
    SrvPref *e = &g_pref[i];
    if (e->n <= 0 || e->n >= np || e->snap.n != e->n || !e->tok) continue;
    if (best && e->n <= best->n) continue;
    if (!memcmp(P, e->tok, (size_t)e->n * sizeof(int))) best = e;
  }
  return best;
}
static void srv_pref_restore(Transformer *tr, SrvPref *e, const SrvSession *S) {
  long t = time_in_ms();
  srv_snap_load(tr, &e->snap);
  e->last_use = time(NULL);
  SRV_PREF_HITS++;
  fprintf(stderr, "[server] session %s: restored the %d-token prefix in %ld ms\n", S && S->id[0] ? S->id : "-",
          e->n, time_in_ms() - t);
}
static int srv_pref_take_ex(Transformer *tr, const int *P, int n, int persist) {
  int minn = tr->config.seq_len / 4;
  if (minn < 128) minn = 128;
  if (minn > 512) minn = 512;
  if (n < minn) return 0;
  SrvPref *e = NULL;
  for (int i = 0; i < SRV_MAX_PREF; i++)
    if (g_pref[i].n == n && g_pref[i].tok && !memcmp(g_pref[i].tok, P, (size_t)n * sizeof(int))) { e = &g_pref[i]; break; }
  if (!e) {
    for (int i = 0; i < SRV_MAX_PREF; i++) if (!g_pref[i].n) { e = &g_pref[i]; break; }
    if (!e) {
      e = &g_pref[0];
      for (int i = 1; i < SRV_MAX_PREF; i++)
        if (g_pref[i].n && g_pref[i].last_use < e->last_use) e = &g_pref[i];
    }
    srv_pref_reset(e);
    e->tok = malloc((size_t)n * sizeof(int));
    if (!e->tok) return 0;
  }
  memcpy(e->tok, P, (size_t)n * sizeof(int));
  if (!srv_snap_take(tr, &e->snap, n)) { srv_pref_reset(e); return 0; }
  e->n = n;
  e->last_use = time(NULL);
  for (;;) {
    size_t tot = 0;
    SrvPref *old = NULL;
    for (int i = 0; i < SRV_MAX_PREF; i++) {
      if (!g_pref[i].n) continue;
      tot += srv_pref_bytes(tr, &g_pref[i]);
      if (&g_pref[i] != e && (!old || g_pref[i].last_use < old->last_use)) old = &g_pref[i];
    }
    if (tot <= SRV_PREF_BUDGET || !old) break;
    srv_pref_reset(old);
  }
  if (persist && SRV_SESS_DIR && SRV_SESS_DIR[0]) {
    snprintf(e->path, sizeof e->path, "%s/.pref-%d-%08x.bin", SRV_SESS_DIR, n, srv_tok_hash(P, n));
    RunState* st = &tr->state;
    int sp = st->snap_pos;
    if (RECURRENT(&tr->config)) st->snap_pos = -1; // the prefix file holds only the prefix state
    if (!sess_write(tr, P, n, e->path)) e->path[0] = '\0';
    if (RECURRENT(&tr->config)) st->snap_pos = sp;
  }
  return 1;
}
static int srv_pref_take(Transformer *tr, const int *P, int n) { return srv_pref_take_ex(tr, P, n, 1); }
static void srv_pref_load(Transformer *tr) {
  if (!SRV_SESS_DIR || !SRV_SESS_DIR[0]) return;
  DIR* d = opendir(SRV_SESS_DIR);
  if (!d) return;
  int* buf = malloc((size_t)tr->config.seq_len * sizeof(int));
  struct dirent* de;
  int cnt = 0;
  while (buf && (de = readdir(d))) {
    if (strncmp(de->d_name, ".pref-", 6) || !strstr(de->d_name, ".bin")) continue;
    int fn = 0;
    unsigned fh = 0;
    if (sscanf(de->d_name, ".pref-%d-%x.bin", &fn, &fh) != 2 || fn <= 0) continue;
    char path[1280];
    snprintf(path, sizeof path, "%s/%s", SRV_SESS_DIR, de->d_name);
    int n = sess_read(tr, buf, tr->config.seq_len, path);
    if (n != fn || n < 128 || srv_tok_hash(buf, n) != fh) continue;
    SrvPref* e = NULL;
    for (int i = 0; i < SRV_MAX_PREF; i++) if (!g_pref[i].n) { e = &g_pref[i]; break; }
    if (!e) {
      e = &g_pref[0];
      for (int i = 1; i < SRV_MAX_PREF; i++)
        if (g_pref[i].n && g_pref[i].last_use < e->last_use) e = &g_pref[i];
      srv_pref_reset(e);
    }
    e->tok = malloc((size_t)n * sizeof(int));
    if (!e->tok || !srv_snap_take(tr, &e->snap, n)) {
      srv_pref_reset(e);
      continue;
    }
    memcpy(e->tok, buf, (size_t)n * sizeof(int));
    e->n = n;
    e->last_use = time(NULL);
    snprintf(e->path, sizeof e->path, "%s", path);
    cnt++;
    fprintf(stderr, "[server] prefix cache: %d tokens loaded from %s\n", n, de->d_name);
  }
  if (d) closedir(d);
  free(buf);
  if (cnt) fprintf(stderr, "[server] %d prefix cache entr%s loaded\n", cnt, cnt == 1 ? "y" : "ies");
}

/* Block-pool / radix KV prefix cache for attention models (non-recurrent, non-GLM): fixed
 * SRV_BLK-token blocks keyed by hash(parent, tokens). Blocks are immutable (copy-on-write: a
 * session appending tokens writes past its matched blocks, never mutates stored ones) and are
 * LRU-evicted under a byte budget. A prefix lookup restores the longest cached block chain into
 * the active KV cache; recurrent models keep using the full-state SrvPref snapshots above. */
#define SRV_BLK 256
#define SRV_MAX_BLK 128
static size_t SRV_BLK_BUDGET = (size_t)512 << 20;
#define SRV_BLK_MAGIC "NBLK0001"
#define SRV_BLK_VER 1u
typedef struct {
  char magic[8];
  uint32_t ver, gs, arch, kv_type, bytes;
  uint64_t hash;
} SrvBlkDisk;
typedef struct { uint64_t hash; uint8_t *data; long last_use; int used; } SrvBlk;
static SrvBlk g_blk[SRV_MAX_BLK];
static SrvBlk *srv_blk_alloc(Transformer *tr);
static int srv_blk_disk_on(void) {
  if (!SRV_SESS_DIR || !SRV_SESS_DIR[0]) return 0;
  const char *e = getenv("RUNQ_BLK_DISK");
  return !e || !e[0] || strcmp(e, "0");
}
static void srv_blk_disk_path(const SrvBlk *e, char *out, size_t cap) {
  snprintf(out, cap, "%s/.blk-%016llx.bin", SRV_SESS_DIR, (unsigned long long)e->hash);
}
static void srv_blk_spill(Transformer *tr, SrvBlk *e) {
  if (!e->used || !e->data || !srv_blk_disk_on()) return;
  const Config *p = &tr->config;
  size_t bytes = sess_region_bytes(p, SRV_BLK, tr->state.kv_type);
  if (bytes == 0) return;
  SrvBlkDisk h;
  memset(&h, 0, sizeof h);
  memcpy(h.magic, SRV_BLK_MAGIC, 8);
  h.ver = SRV_BLK_VER; h.gs = (uint32_t)GS; h.arch = (uint32_t)ARCH;
  h.kv_type = (uint32_t)tr->state.kv_type; h.bytes = (uint32_t)bytes; h.hash = e->hash;
  char path[1280], tmp[1320];
  srv_blk_disk_path(e, path, sizeof path);
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  FILE *f = fopen(tmp, "wb");
  if (!f) return;
  int ok = fwrite(&h, 1, sizeof h, f) == sizeof h && fwrite(e->data, 1, bytes, f) == bytes && fclose(f) == 0;
  if (ok && rename(tmp, path) == 0) {
    fprintf(stderr, "[server] KV block spilled to disk: %s (%zu bytes)\n", path, bytes);
  } else remove(tmp);
}
static SrvBlk *srv_blk_from_disk(Transformer *tr, uint64_t h) {
  if (!srv_blk_disk_on()) return NULL;
  const Config *p = &tr->config;
  size_t bytes = sess_region_bytes(p, SRV_BLK, tr->state.kv_type);
  SrvBlk tmp; memset(&tmp, 0, sizeof tmp); tmp.hash = h;
  char path[1280];
  srv_blk_disk_path(&tmp, path, sizeof path);
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  SrvBlkDisk hd;
  int ok = fread(&hd, 1, sizeof hd, f) == sizeof hd &&
           !memcmp(hd.magic, SRV_BLK_MAGIC, 8) && hd.ver == SRV_BLK_VER &&
           hd.gs == (uint32_t)GS && hd.arch == (uint32_t)ARCH &&
           hd.kv_type == (uint32_t)tr->state.kv_type && hd.bytes == (uint32_t)bytes && hd.hash == h;
  if (!ok) { fclose(f); return NULL; }
  SrvBlk *e = srv_blk_alloc(tr);
  if (!e) { fclose(f); return NULL; }
  if (fread(e->data, 1, bytes, f) != bytes) {
    fclose(f);
    free(e->data); memset(e, 0, sizeof *e);
    return NULL;
  }
  fclose(f);
  e->hash = h; e->used = 1; e->last_use = time(NULL);
  fprintf(stderr, "[server] KV block loaded from disk: %s (%zu bytes)\n", path, bytes);
  return e;
}
static int srv_blk_ok(const Config *p) {
  return !p->glm && p->n_attn > 0 && p->seq_len >= SRV_BLK &&
         (SRV_BLK * p->head_dim) % GS == 0 && (SRV_BLK * p->head_dim) % 32 == 0;
}
static uint64_t srv_blk_hash(uint64_t parent, const int *tok, int n) {
  uint64_t h = parent ^ 1469598103934665603ULL;
  for (int i = 0; i < n; i++) { h ^= (uint32_t)tok[i]; h *= 1099511628211ULL; }
  return h;
}
static void srv_blk_shift(RunState *d, const RunState *s, const Config *p, int b) {
  *d = *s;
  const size_t off = (size_t)b * SRV_BLK * p->head_dim;
  if (s->key_cache) { d->key_cache = s->key_cache + off; d->value_cache = s->value_cache + off; }
  if (s->key_cache_q) {
    d->key_cache_q = s->key_cache_q + off; d->value_cache_q = s->value_cache_q + off;
    d->key_cache_s = s->key_cache_s + off / GS; d->value_cache_s = s->value_cache_s + off / GS;
  }
  if (s->key_cache_q4) {
    d->key_cache_q4 = s->key_cache_q4 + off / 2; d->value_cache_q4 = s->value_cache_q4 + off / 2;
    d->key_cache_s4 = s->key_cache_s4 + off / 32; d->key_cache_m4 = s->key_cache_m4 + off / 32;
    d->value_cache_s4 = s->value_cache_s4 + off / 32; d->value_cache_m4 = s->value_cache_m4 + off / 32;
  }
}
static SrvBlk *srv_blk_find(uint64_t h) {
  for (int i = 0; i < SRV_MAX_BLK; i++) if (g_blk[i].used && g_blk[i].hash == h) return &g_blk[i];
  return NULL;
}
static SrvBlk *srv_blk_alloc(Transformer *tr) {
  const Config *p = &tr->config;
  size_t bytes = sess_region_bytes(p, SRV_BLK, tr->state.kv_type);
  SrvBlk *e = NULL;
  for (int i = 0; i < SRV_MAX_BLK; i++) if (!g_blk[i].used) { e = &g_blk[i]; break; }
  if (!e) {
    e = &g_blk[0];
    for (int i = 1; i < SRV_MAX_BLK; i++)
      if (g_blk[i].used && g_blk[i].last_use < e->last_use) e = &g_blk[i];
    srv_blk_spill(tr, e);
    free(e->data); memset(e, 0, sizeof *e);
  }
  uint8_t *data = malloc(bytes);
  if (!data) return NULL;
  for (;;) {
    size_t tot = 0;
    SrvBlk *old = NULL;
    for (int i = 0; i < SRV_MAX_BLK; i++)
      if (g_blk[i].used) { tot += bytes; if (&g_blk[i] != e && (!old || g_blk[i].last_use < old->last_use)) old = &g_blk[i]; }
    const char *bm = getenv("RUNQ_BLK_MB");
    size_t budget = SRV_BLK_BUDGET;
    if (bm && atoi(bm) > 0) budget = (size_t)atoi(bm) << 20;
    if (tot + bytes <= budget || !old) break;
    srv_blk_spill(tr, old);
    free(old->data); memset(old, 0, sizeof *old);
  }
  e->data = data; e->used = 1; e->last_use = time(NULL);
  return e;
}
static void srv_blk_take(Transformer *tr, const int *P, int n) {
  const Config *p = &tr->config;
  if (!srv_blk_ok(p) || n < SRV_BLK) return;
  uint64_t h = 0;
  int nb = n / SRV_BLK;
  for (int b = 0; b < nb; b++) {
    h = srv_blk_hash(h, P + b * SRV_BLK, SRV_BLK);
    SrvBlk *e = srv_blk_find(h);
    if (e) { e->last_use = time(NULL); continue; }
    e = srv_blk_from_disk(tr, h);
    if (e) continue;
    e = srv_blk_alloc(tr);
    if (!e) return;
    Transformer tmp = *tr;
    srv_blk_shift(&tmp.state, &tr->state, p, b);
    sess_region_save(&tmp, SRV_BLK, e->data);
    e->hash = h;
  }
}
static int srv_blk_restore(Transformer *tr, const int *P, int np) {
  const Config *p = &tr->config;
  if (!srv_blk_ok(p) || np <= SRV_BLK) return 0;
  uint64_t h = 0;
  int maxb = (np - 1) / SRV_BLK, got = 0;
  for (int b = 0; b < maxb; b++) {
    h = srv_blk_hash(h, P + b * SRV_BLK, SRV_BLK);
    SrvBlk *e = srv_blk_find(h);
    if (!e) e = srv_blk_from_disk(tr, h);
    if (!e) break;
    e->last_use = time(NULL);
    Transformer tmp = *tr;
    srv_blk_shift(&tmp.state, &tr->state, p, b);
    sess_region_load(&tmp, SRV_BLK, e->data);
    got++;
  }
  if (got) SRV_BLK_HIT_TOKENS += (long)got * SRV_BLK;
  return got * SRV_BLK;
}

static int srv_blk_disk_ok(Transformer *tr, uint64_t h) {
  if (!srv_blk_disk_on()) return 0;
  const Config *p = &tr->config;
  size_t bytes = sess_region_bytes(p, SRV_BLK, tr->state.kv_type);
  SrvBlk tmp; memset(&tmp, 0, sizeof tmp); tmp.hash = h;
  char path[1280];
  srv_blk_disk_path(&tmp, path, sizeof path);
  FILE *f = fopen(path, "rb");
  if (!f) return 0;
  SrvBlkDisk hd;
  int ok = fread(&hd, 1, sizeof hd, f) == sizeof hd &&
           !memcmp(hd.magic, SRV_BLK_MAGIC, 8) && hd.ver == SRV_BLK_VER &&
           hd.gs == (uint32_t)GS && hd.arch == (uint32_t)ARCH &&
           hd.kv_type == (uint32_t)tr->state.kv_type && hd.bytes == (uint32_t)bytes && hd.hash == h;
  fclose(f);
  return ok;
}

// Hybrid per-block recurrent checkpoints: attention KV lives in the SrvBlk cache, while the
// recurrent/conv state at a block boundary is much larger (~160 MB for Qwen3.8). Keep a bounded
// LRU of exact float checkpoints keyed by the same block hash chain; restoring a boundary restores
// the KV blocks and the recurrent state together.
#define SRV_MAX_HBLK 128
#define SRV_HBLK_STRIDE 512 // 2 x SRV_BLK: matches BATCH_MAX so hybrid prefill batching is unchanged
static size_t SRV_HBLK_BUDGET = (size_t)8 << 30;
typedef struct { uint64_t hash; int n; float *S, *conv; long last_use; int used; } SrvHBlk;
static SrvHBlk g_hblk[SRV_MAX_HBLK];
static uint64_t srv_hblk_hash(const int *P, int n) {
  uint64_t h = 0;
  for (int b = 0; b < n / SRV_BLK; b++) h = srv_blk_hash(h, P + b * SRV_BLK, SRV_BLK);
  return h;
}
static size_t srv_hblk_budget(void) {
  const char *e = getenv("RUNQ_HBLK_GB");
  if (e) { int g = atoi(e); return g > 0 ? (size_t)g << 30 : 0; }
  return SRV_HBLK_BUDGET;
}
static SrvHBlk *srv_hblk_find(uint64_t h, int n) {
  for (int i = 0; i < SRV_MAX_HBLK; i++)
    if (g_hblk[i].used && g_hblk[i].hash == h && g_hblk[i].n == n) return &g_hblk[i];
  return NULL;
}
static void srv_hblk_free(SrvHBlk *e) {
  free(e->S); free(e->conv); memset(e, 0, sizeof *e);
}
static void srv_hblk_take(Transformer *tr, const int *P, int n) {
  const Config *p = &tr->config;
  size_t budget = srv_hblk_budget();
  if (!budget || !RECURRENT(p) || p->glm || !srv_blk_ok(p) || n < SRV_HBLK_STRIDE || (n % SRV_HBLK_STRIDE) != 0) return;
  uint64_t h = srv_hblk_hash(P, n);
  SrvHBlk *e = srv_hblk_find(h, n);
  if (e) { e->last_use = time(NULL); return; }
  size_t sf = hyb_state_floats(p), cf = hyb_conv_floats(p);
  size_t bytes = (sf + cf) * sizeof(float);
  e = NULL;
  for (int i = 0; i < SRV_MAX_HBLK; i++) if (!g_hblk[i].used) { e = &g_hblk[i]; break; }
  if (!e) {
    e = &g_hblk[0];
    for (int i = 1; i < SRV_MAX_HBLK; i++)
      if (g_hblk[i].used && g_hblk[i].last_use < e->last_use) e = &g_hblk[i];
    srv_hblk_free(e);
  }
  for (;;) {
    size_t cnt = 0; SrvHBlk *old = NULL;
    for (int i = 0; i < SRV_MAX_HBLK; i++)
      if (g_hblk[i].used && &g_hblk[i] != e) {
        cnt++;
        if (!old || g_hblk[i].last_use < old->last_use) old = &g_hblk[i];
      }
    if (cnt * bytes <= budget || !old) break;
    srv_hblk_free(old);
  }
  e->S = malloc(sf * sizeof(float));
  e->conv = malloc(cf * sizeof(float));
  if (!e->S || !e->conv) { srv_hblk_free(e); return; }
  memcpy(e->S, tr->state.lin_S, sf * sizeof(float));
  memcpy(e->conv, tr->state.conv_state, cf * sizeof(float));
  e->hash = h; e->n = n; e->used = 1; e->last_use = time(NULL);
}
static int srv_hblk_restore(Transformer *tr, const int *P, int np, int limit, int cur_reuse) {
  const Config *p = &tr->config;
  if (!srv_hblk_budget() || !RECURRENT(p) || p->glm || !srv_blk_ok(p)) return 0;
  int cap = limit < np - 1 ? limit : np - 1;
  int maxn = cap / SRV_HBLK_STRIDE * SRV_HBLK_STRIDE;
  if (maxn <= 0) return 0;
  int maxb = maxn / SRV_BLK;
  uint64_t h = 0;
  SrvHBlk *best = NULL;
  int bestb = 0;
  for (int b = 1; b <= maxb; b++) {
    h = srv_blk_hash(h, P + (b - 1) * SRV_BLK, SRV_BLK);
    if (b * SRV_BLK < SRV_HBLK_STRIDE || (b * SRV_BLK) % SRV_HBLK_STRIDE) continue;
    SrvHBlk *e = srv_hblk_find(h, b * SRV_BLK);
    if (e && e->n > cur_reuse) { best = e; bestb = b; }
  }
  if (!best) return 0;
  // every attention KV block of this prefix must be available (RAM or disk tier)
  uint64_t hh = 0;
  for (int b = 0; b < bestb; b++) {
    hh = srv_blk_hash(hh, P + b * SRV_BLK, SRV_BLK);
    if (!srv_blk_find(hh) && !srv_blk_disk_ok(tr, hh)) return 0;
  }
  int got = srv_blk_restore(tr, P, bestb * SRV_BLK + 1);
  if (got != bestb * SRV_BLK) return 0;
  memcpy(tr->state.lin_S, best->S, hyb_state_floats(p) * sizeof(float));
  memcpy(tr->state.conv_state, best->conv, hyb_conv_floats(p) * sizeof(float));
  tr->state.next_pos = best->n;
  best->last_use = time(NULL);
  fprintf(stderr, "[server] hybrid block checkpoint restored: %d tokens\n", best->n);
  return best->n;
}

#define SRV_TURN_BUDGET ((size_t)4 << 30) // recurrent turn slots across sessions (one is ~160 MB)
static void srv_turn_free(SrvTurn *t) {
  free(t->S);
  free(t->conv);
  memset(t, 0, sizeof *t);
}
static void srv_turn_budget(Transformer *tr, SrvSession *keep) {
  const Config *p = &tr->config;
  if (!RECURRENT(p)) return;
  const size_t bytes = (hyb_state_floats(p) + hyb_conv_floats(p)) * sizeof(float);
  for (;;) {
    size_t total = 0;
    SrvSession *old = NULL;
    for (int i = 0; i < g_nsessions; i++) {
      SrvSession *s = &g_sessions[i];
      if (!s->turn.S) continue;
      total += bytes;
      if (s != keep && (!old || s->turn.last_use < old->turn.last_use)) old = s;
    }
    if (total <= SRV_TURN_BUDGET || !old) return;
    srv_turn_free(&old->turn);
  }
}
// copy a recurrent state (lin_S/conv) at pos into the session's turn slot
static int srv_turn_put(Transformer *tr, SrvSession *S, const float *Ssrc, const float *conv, int pos, const int *tok) {
  const Config *p = &tr->config;
  if (!RECURRENT(p) || pos <= 0 || !Ssrc || !conv) return 0;
  size_t sf = hyb_state_floats(p), cf = hyb_conv_floats(p);
  if (!S->turn.S) {
    S->turn.S = malloc(sf * sizeof(float));
    S->turn.conv = malloc(cf * sizeof(float));
  }
  if (!S->turn.S || !S->turn.conv) {
    srv_turn_free(&S->turn);
    return 0;
  }
  memcpy(S->turn.S, Ssrc, sf * sizeof(float));
  memcpy(S->turn.conv, conv, cf * sizeof(float));
  S->turn.pos = pos;
  S->turn.hash = srv_tok_hash(tok, pos);
  S->turn.last_use = time(NULL);
  srv_turn_budget(tr, S);
  return 1;
}
// restore the session's turn state at pos; 1 if the tokens still match the slot
static int srv_turn_restore(Transformer *tr, SrvSession *S, const int *tok, int pos) {
  const Config *p = &tr->config;
  if (!RECURRENT(p) || !S->turn.S || !S->turn.conv || S->turn.pos != pos || pos <= 0) return 0;
  if (S->turn.hash != srv_tok_hash(tok, pos)) return 0;
  memcpy(tr->state.lin_S, S->turn.S, hyb_state_floats(p) * sizeof(float));
  memcpy(tr->state.conv_state, S->turn.conv, hyb_conv_floats(p) * sizeof(float));
  tr->state.next_pos = pos;
  S->turn.last_use = time(NULL);
  return 1;
}

static SrvSession *srv_session(const char *id, int cap) {
  for (int i = 0; i < g_nsessions; i++)
    if (!strcmp(g_sessions[i].id, id)) return &g_sessions[i];
  if (g_nsessions >= SRV_MAX_SESS) return &g_fallback;
  SrvSession *S = &g_sessions[g_nsessions++];
  memset(S, 0, sizeof *S);
  snprintf(S->id, sizeof S->id, "%s", id);
  S->cap = cap;
  S->tok = malloc((size_t)cap * sizeof(int));
  return S;
}

// per-session recurrent state for the batched hybrid path; allocated lazily and freed on eviction
static void srv_hyb_free(SrvSession *S) {
  free(S->hyb_S); free(S->hyb_conv);
  S->hyb_S = S->hyb_conv = NULL;
}
static void srv_hyb_ensure(Transformer *tr, SrvSession *S) {
  if (!RECURRENT(&tr->config) || S->hyb_S) return;
  size_t sf = hyb_state_floats(&tr->config), cf = hyb_conv_floats(&tr->config);
  S->hyb_S = alloc_interleaved(sf * sizeof(float));
  S->hyb_conv = alloc_interleaved(cf * sizeof(float));
  memset(S->hyb_S, 0, sf * sizeof(float));
  memset(S->hyb_conv, 0, cf * sizeof(float));
}

// keep only [A-Za-z0-9._-] so the id is a safe file name
static void srv_sanitize_id(char *id) {
  for (char *c = id; *c; c++)
    if (!isalnum((unsigned char)*c) && *c != '-' && *c != '_' && *c != '.') *c = '_';
  id[63] = '\0';
}

static void srv_journal(const SrvSession *S, const char *body, int np, int gen, int reuse, const char *finish) {
  if (!SRV_SESS_DIR || S == &g_fallback) return;
  char path[1200];
  snprintf(path, sizeof path, "%s/%s.jsonl", SRV_SESS_DIR, S->id);
  struct stat st;
  if (!stat(path, &st) && st.st_size > (200 << 20)) { // keep one backup of an overgrown journal
    char old[1208];
    snprintf(old, sizeof old, "%s.1", path);
    rename(path, old);
  }
  FILE *f = fopen(path, "a");
  if (!f) return;
  fprintf(f, "{\"ts\": %ld, \"session\": \"%s\", \"prompt_tokens\": %d, \"completion_tokens\": %d, \"cached_tokens\": %d, "
             "\"finish\": \"%s\", \"body\": ",
          (long)time(NULL), S->id, np, gen, reuse, finish);
  fputs(body, f); // the raw request JSON, embedded as an object
  fputs("}\n", f);
  fclose(f);
}

static void srv_chat(Transformer *tr, Tokenizer *tk, Sampler *sp, const char *sess_hdr, int fd, const char *body) {
  const int ctx = tr->config.seq_len;
  const long t_req = time_in_ms();
  JNode *req = json_parse(body, NULL);
  JNode *messages = req ? json_get(req, "messages") : NULL;
  if (!req || req->type != J_OBJ || !messages || messages->type != J_ARR || !messages->child) {
    srv_error(fd, 400, "invalid_request_error", "the body must be a JSON object with a non-empty messages array");
    json_free(req);
    return;
  }
  JNode *v;
  if ((v = json_get(req, "n")) && v->type == J_NUM && atoi(v->str) != 1) {
    srv_error(fd, 400, "invalid_request_error", "only n = 1 is supported");
    json_free(req);
    return;
  }
  // session identity: a body field wins, then the client's session headers; "default" if none
  char sid[72] = "default";
  JNode *sj = json_get(req, "session_id");
  if (!sj) sj = json_get(req, "conversation_id");
  if (sj && sj->type == J_STR && sj->str[0]) snprintf(sid, sizeof sid, "%s", sj->str);
  else if (sess_hdr && sess_hdr[0]) snprintf(sid, sizeof sid, "%s", sess_hdr);
  srv_sanitize_id(sid);
  SrvSession *S = srv_session(sid, tr->config.seq_len);
  S->last_use = time(NULL);
  long t_restore = 0;
  if (S != g_live) { // the model holds another session's state: swap ours in
    long sw0 = time_in_ms();
    if (g_live && g_live != &g_fallback && g_live->n > 0) // keep the outgoing state for a fast swap-back
      srv_snap_take(tr, &g_live->snap, g_live->n);
    int loaded = 0, from_mem = 0;
    if (S->snap.n == S->n && S->n > 0) { // fresh in-memory snapshot: a memcpy swap
      srv_snap_load(tr, &S->snap);
      loaded = S->n;
      from_mem = 1;
    } else if (SRV_SESS_DIR && S != &g_fallback) {
      char path[1200];
      snprintf(path, sizeof path, "%s/%s.bin", SRV_SESS_DIR, S->id);
      loaded = sess_read(tr, S->tok, S->cap, path);
    }
    if (loaded > 0) {
      if (RECURRENT(&tr->config) && tr->state.snap_S && tr->state.snap_pos > 0)
        srv_turn_put(tr, S, tr->state.snap_S, tr->state.snap_conv, tr->state.snap_pos, S->tok);
      t_restore = time_in_ms() - sw0;
      fprintf(stderr, "[server] session %s: restored %d tokens from %s in %ld ms\n", S->id, loaded,
              from_mem ? "memory" : "disk", t_restore);
      S->n = loaded;
      S->live = 1;
    } else {
      if (S->n > 0) fprintf(stderr, "[server] session %s: state gone, re-processing from scratch\n", S->id);
      S->n = 0; // no dump (or it does not match this model): the prompt below re-processes everything
    }
    if (g_live) g_live->live = 0;
    g_live = S;
  }
  // per-request settings (restored at the end)
  const float temp0 = sp->temperature, topp0 = sp->topp, minp0 = sp->min_p;
  const float pp0 = sp->presence_penalty, fp0 = sp->frequency_penalty;
  const int think0 = THINK;
  const int gram0 = sp->gram_mode;
  LoRAAdapter *lora0 = lora_active_ptr();
  sp->tk = tk;
  sp->gram_mode = 0;
  { JNode *lj = json_get(req, "lora");
    if (lj && lj->type == J_STR) { if (lj->str[0]) lora_select(lj->str); else lora_select(NULL); } }
  { JNode *rf = json_get(req, "response_format");
    if (rf && rf->type == J_OBJ) { JNode *ty = json_get(rf, "type");
      if (ty && ty->type == J_STR && (!strcmp(ty->str, "json_object") || !strcmp(ty->str, "json_schema"))) sp->gram_mode = 1; } }
  if ((v = json_get(req, "temperature")) && v->type == J_NUM) sp->temperature = atof(v->str);
  if ((v = json_get(req, "top_p")) && v->type == J_NUM) sp->topp = atof(v->str);
  if ((v = json_get(req, "min_p")) && v->type == J_NUM) sp->min_p = atof(v->str);
  if ((v = json_get(req, "presence_penalty")) && v->type == J_NUM) sp->presence_penalty = atof(v->str);
  if ((v = json_get(req, "frequency_penalty")) && v->type == J_NUM) sp->frequency_penalty = atof(v->str);
  if (sp->topp <= 0.0f || sp->topp > 1.0f) sp->topp = 1.0f;
  if (sp->min_p < 0.0f || sp->min_p > 1.0f) sp->min_p = 0.0f;
  if (sp->presence_penalty < -2.0f || sp->presence_penalty > 2.0f) sp->presence_penalty = 0.0f;
  if (sp->frequency_penalty < -2.0f || sp->frequency_penalty > 2.0f) sp->frequency_penalty = 0.0f;
  if ((v = json_get(req, "seed")) && v->type == J_NUM) sp->rng_state = (unsigned long long)atoll(v->str) + 1;
  if ((v = json_get(req, "reasoning_effort")) && v->type == J_STR) THINK = strcmp(v->str, "none") && strcmp(v->str, "minimal");
  JNode *kw = json_get(req, "chat_template_kwargs");
  if (kw && (v = json_get(kw, "enable_thinking")) && v->type == J_BOOL) THINK = v->boolean;
  int max_gen = 0;
  if ((v = json_get(req, "max_completion_tokens")) && v->type == J_NUM) max_gen = atoi(v->str);
  else if ((v = json_get(req, "max_tokens")) && v->type == J_NUM) max_gen = atoi(v->str);
  JNode *so = json_get(req, "stream_options");
  int include_usage = so && (v = json_get(so, "include_usage")) && v->type == J_BOOL && v->boolean;

  SrvReq r = {.fd = fd};
  r.stream = (v = json_get(req, "stream")) && v->type == J_BOOL && v->boolean;
  JNode *stop = json_get(req, "stop");
  char *stops[8];
  if (stop && stop->type == J_STR && stop->str[0]) stops[r.n_stops++] = stop->str;
  else if (stop && stop->type == J_ARR)
    for (JNode *s = stop->child; s && r.n_stops < 8; s = s->next)
      if (s->type == J_STR && s->str[0]) stops[r.n_stops++] = s->str;
  r.stops = stops;
  for (int i = 0; i < r.n_stops; i++) if (strlen(stops[i]) > r.max_stop) r.max_stop = strlen(stops[i]);

  Tools rt;
  JNode *tc = json_get(req, "tool_choice");
  int use_tools = !(tc && tc->type == J_STR && !strcmp(tc->str, "none"));
  g_tools = use_tools && request_tools(json_get(req, "tools"), &rt) ? &rt : NULL;
  if (!g_tools && use_tools && SRV_TOOLS) g_tools = SRV_TOOLS; // -f tools.json: tools the server runs itself
  const int own_tools = SRV_TOOLS && g_tools == SRV_TOOLS;

  char err[256];
  int *P = malloc(((size_t)strlen(body) + 65536) * sizeof(int));
  int sys_len = 0;
  int np = render_chat(tk, messages, P, err, sizeof err, &sys_len);
  int status = 0;
  if (np < 0) { srv_error(fd, 400, "invalid_request_error", err); status = 1; }
  if (!status && np + 1 >= ctx) { // the conversation outgrew the window: drop its oldest tokens
    // (the system prefix and the newest turns stay; agent clients handle a shortened history far
    // better than a permanent error; recurrent models pay a re-prefill of the kept tail)
    int keep = ctx - sys_len - 2048; // ...and room for the reply
    if (keep < 256) keep = 256;
    if (sys_len + keep < np) {
      memmove(P + sys_len, P + np - keep, (size_t)keep * sizeof(int));
      fprintf(stderr, "[server] context window full: dropped %d old tokens (kept the system prefix and the last %d)\n",
              np - sys_len - keep, keep);
      np = sys_len + keep;
    }
  }
  if (!status && np + 1 >= ctx) {
    snprintf(err, sizeof err, "the prompt is %d tokens, the context window is %d (-c)", np, ctx);
    srv_error(fd, 400, "context_length_exceeded", err);
    status = 1;
  }
  if (status) goto done;

  // for a stream: answer with the headers immediately and keep the connection warm with SSE
  // comment lines while the prompt is being processed (prefill can take a minute)
  snprintf(r.id, sizeof r.id, "chatcmpl-%lx%04x", (unsigned long)time(NULL), (unsigned)(rand() & 0xffff));
  r.created = time(NULL);
  sb_puts(&r.content, "");
  sb_puts(&r.reasoning, "");
  ReplySink sink = {.text = srv_text, .ctx = &r, .max_gen = max_gen, .stop = r.failed};
  volatile int hb_stop = 0, hb_failed = 0;
  SrvHb hb = {.fd = fd, .stop = &hb_stop, .failed = &hb_failed, .abort = &g_srv_abort};
  pthread_t hbt;
  int hb_on = 0;
  if (r.stream) {
    const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                      "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    srv_write(&r, hdr, strlen(hdr));
    SBuf b = {0};
    srv_chunk_head(&r, &b);
    sb_puts(&b, ", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\n");
    srv_write(&r, b.buf, b.len);
    free(b.buf);
    if (!r.failed) {
      hb_on = 1;
      r.hb_stop = &hb_stop;
      pthread_create(&hbt, NULL, srv_heartbeat, &hb);
    }
  }

  // reuse the longest common prefix of the session's token history (GLM and other recurrent
  // models can only resume where the state stands: the end of the history, the snapshot, or 0);
  // the shared system prefix of agent clients is reused across sessions (state restore / KV)
  long t0 = time_in_ms();
  srv_trace("request_start", S->id, np, 0);
  int lcp = 0;
  while (lcp < S->n && lcp < np && S->tok[lcp] == P[lcp]) lcp++;
  const int rec = RECURRENT(&tr->config);
  SrvSys *sys_slot = sys_len >= SRV_SYS_MIN && sys_len < np ? srv_sys_find(P, sys_len) : NULL;
  int sys_cap = sys_len >= SRV_SYS_MIN && sys_len < np && !sys_slot; // a new distinct system prefix
  int reuse;
  if (!rec) {
    reuse = lcp < np ? lcp : np - 1; // at least one token is fed to get the logits
    if (sys_slot && reuse < sys_len) {
      srv_sys_restore(tr, sys_slot, S); // restore the shared prefix's caches (state stands at sys_len)
      reuse = sys_len;
    }
  } else if (sys_slot && S->n < sys_len) {
    srv_sys_restore(tr, sys_slot, S); // state stands at sys_len now
    reuse = sys_len; // a fresh session with the shared system prefix resumes right after it
  } else if (lcp == S->n && S->n < np) {
    reuse = S->n; // the state is exactly at the end of the shared prefix
  } else if (S->turn.pos > 0 && S->turn.pos < np && S->turn.pos <= lcp &&
             srv_turn_restore(tr, S, P, S->turn.pos)) {
    reuse = S->turn.pos; // retry/regenerate: resume from the prompt-end state
    fprintf(stderr, "[server] session %s: restored the turn slot at %d tok\n", S->id, reuse);
  } else if (sys_slot) {
    srv_sys_restore(tr, sys_slot, S);
    reuse = sys_len; // a diverged session with the same system prefix still beats a full re-feed
  } else {
    reuse = 0;
  }
  SrvPref *pref = srv_pref_find(P, np);
  if (pref && pref->n > reuse) { // longest shared prompt prefix cached by an earlier request/session
    srv_pref_restore(tr, pref, S);
    reuse = pref->n;
    memcpy(S->tok, P, (size_t)reuse * sizeof(int));
    if (S->n < reuse) S->n = reuse;
  }
  if (!rec && !tr->config.glm) {
    int br = srv_blk_restore(tr, P, np);
    if (br > reuse) {
      reuse = br;
      memcpy(S->tok, P, (size_t)reuse * sizeof(int));
      if (S->n < reuse) S->n = reuse;
    }
  } else if (rec && !tr->config.glm) {
    int hb = srv_hblk_restore(tr, P, np, np - 1, reuse);
    if (hb > reuse) {
      reuse = hb;
      memcpy(S->tok, P, (size_t)reuse * sizeof(int));
      if (S->n < reuse) S->n = reuse;
    }
  }
  if (S->n > 0 && reuse < S->n) {
    // the request does not continue this session's history (a stray client reused the id, or the
    // history was edited): the session restarts from this request (the shared KV prefix is reused,
    // the new branch overwrites the tail). Keep the previous state on disk under ".fork" — but only
    // when a meaningful part of the history matched: opencode sends its title request and its agent
    // request under one session id with different system prompts (they share ~10 tokens), and that
    // throwaway state is not worth a fork file on every session start
    int keep_fork = lcp >= 256 || lcp * 4 >= S->n;
    if (keep_fork && SRV_SESS_DIR && S != &g_fallback) {
      char old[1208], fork[1216];
      snprintf(old, sizeof old, "%s/%s.bin", SRV_SESS_DIR, S->id);
      snprintf(fork, sizeof fork, "%s/%s.fork.bin", SRV_SESS_DIR, S->id);
      if (rename(old, fork) == 0)
        fprintf(stderr, "[server] session %s: diverging request (shared %d of %d tok), the session restarts; "
                "previous state kept at %s.fork.bin\n", S->id, lcp, S->n, S->id);
    } else if (!keep_fork) {
      fprintf(stderr, "[server] session %s: diverging request (shared %d of %d tok), the session restarts\n",
              S->id, lcp, S->n);
    }
    S->last_dump = 0; // the branch changed: do not throttle the next dump, or a restart loses it
    S->dumped_n = 0;
  }
  if (reuse == sys_len && S->n < sys_len)
    memcpy(S->tok, P, (size_t)sys_len * sizeof(int)); // the session inherits the shared system prefix
  if (DRAFT_POS > reuse) DRAFT_POS = reuse;
  ChatHistory h = {.tok = S->tok, .n = reuse, .cap = ctx, .sys_len = 0, .turn = NULL, .n_turns = 0};
  SrvSys *cap_slot = NULL;
  if (sys_cap) { // remember the new system prefix (its full state is captured during the feed below)
    cap_slot = srv_sys_slot();
    if (cap_slot->n < sys_len) {
      free(cap_slot->tok);
      cap_slot->tok = malloc((size_t)sys_len * sizeof(int));
    }
    if (cap_slot->tok) {
      memcpy(cap_slot->tok, P, (size_t)sys_len * sizeof(int));
      cap_slot->n = sys_len;
      cap_slot->snap.n = 0;
    } else {
      cap_slot = NULL;
    }
  }
  // recurrent: save the state one token before the end of the prompt, so that the same prompt again
  // (a retry, a regenerate) or any continuation of it can start from there; a new system prefix is
  // captured at its end on the way (a copy of the full state, so feeding on cannot corrupt it).
  // g_srv_abort (set by the keep-alive thread when the client goes away) stops the prefill between
  // blocks: the session keeps the processed prefix, a retry feeds only the rest.
  if (np - reuse > 512) // a long prefill is the hot phase (minutes at full load): log that it starts
    fprintf(stderr, "[server] prefill start: %d tok to process (%d of %d cached), session %s\n", np - reuse, reuse, np,
            S->id[0] ? S->id : "-");
  g_srv_abort = 0;
  if (rec && np - 1 > reuse) {
    int cap_mid = (cap_slot && reuse < sys_len) ? sys_len : -1;
    int mid = ((np - 1) / SRV_BLK) * SRV_BLK;
    int pos = reuse;
    while (pos < np - 1) {
      int next;
      if (cap_mid > 0 && pos < cap_mid) next = cap_mid;
      else {
        next = ((pos / SRV_HBLK_STRIDE) + 1) * SRV_HBLK_STRIDE;
        if (next > np - 1) next = np - 1;
      }
      if (next <= pos) next = np - 1;
      if (!chat_feed(tr, &h, P + pos, next - pos)) break;
      pos = h.n;
      if (g_srv_abort) break;
      if (cap_mid > 0 && pos == cap_mid) {
        if (srv_snap_take(tr, &cap_slot->snap, sys_len) && SRV_SESS_DIR) { // keep the prefix warm across restarts
          char path[1200];
          snprintf(path, sizeof path, "%s/.sys-%08x.bin", SRV_SESS_DIR, srv_tok_hash(P, sys_len));
          sess_write(tr, P, sys_len, path); // best effort
        }
      }
      if (pos < np - 1 && pos % SRV_HBLK_STRIDE == 0) {
        srv_hblk_take(tr, P, pos);
        if (pos == mid) srv_pref_take_ex(tr, P, mid, 0); // keep the existing full-state mid checkpoint too
      }
    }
  }
  if (rec && !g_srv_abort && h.n == np - 1) {
    hybrid_snapshot(tr);
    srv_turn_put(tr, S, tr->state.lin_S, tr->state.conv_state, h.n, S->tok);
    if (reuse < np - 1) srv_pref_take(tr, P, np - 1);
  }
  float *logits = g_srv_abort ? NULL : chat_feed(tr, &h, P + h.n, np - h.n);
  if (!rec && logits && reuse < np - 1) srv_pref_take(tr, P, np - 1);
  if (logits && reuse < np - 1 && srv_blk_ok(&tr->config)) srv_blk_take(tr, P, np - 1);
  long t1 = time_in_ms();
  srv_trace("prefill_end", S->id, np - reuse, t1 - t0);
  if (!logits) { // client gone mid-prefill: keep the processed prefix (the snapshot below), skip the reply
    fprintf(stderr, "[server] prompt %d tok: client gone at %d tok, prefill aborted\n", np, h.n);
    S->n = h.n;
    r.failed = 1;
  } else if (cap_slot && !rec && cap_slot->snap.n != sys_len) {
    // attention models feed the whole prompt in one pass: capture the prefix state now
    if (srv_snap_take(tr, &cap_slot->snap, sys_len) && SRV_SESS_DIR) { // keep it warm across restarts
      char path[1200];
      snprintf(path, sizeof path, "%s/.sys-%08x.bin", SRV_SESS_DIR, srv_tok_hash(P, sys_len));
      sess_write(tr, P, sys_len, path); // best effort
    }
  }

  g_sink = &sink;
  JNode *calls[MAX_CALLS_PER_REPLY];
  int ended = 0, gen = 0, n_calls = 0;
  if (!r.failed) n_calls = chat_reply(tr, tk, sp, &h, logits, &ended, &gen, calls);
  if (own_tools) { // server-side tools: run the calls here, the client sees only the text (no tool_calls)
    SBuf prefix = {0}; // template text owed after each reply (end of turn markers)
    sb_puts(&prefix, "");
    for (int round = 0; n_calls > 0 && !r.failed && !r.stop_hit && round < 16; round++) {
      if (!ended) sb_puts(&prefix, end_text());
      sb_puts(&prefix, after_end());
      int nc = n_calls;
      char *outs[MAX_CALLS_PER_REPLY];
      for (int i = 0; i < nc; i++) {
        char *shown = NULL;
        outs[i] = tools_run(g_tools, calls[i], &shown, 1);
        fprintf(stderr, "[server] tool %s -> %zu bytes\n", json_get(calls[i], "name")->str, strlen(outs[i]));
        free(shown);
        json_free(calls[i]);
      }
      n_calls = 0;
      int m = build_tool_results(tk, prefix.buf, outs, nc, P, 0); // P is scratch after the prefill
      for (int i = 0; i < nc; i++) free(outs[i]);
      prefix.len = 0;
      prefix.buf[0] = '\0';
      if (h.n + m + 512 >= h.cap) { // no turn dropping here: the client owns the history
        fprintf(stderr, "[server] tool output does not fit the context window (%d tokens)\n", h.cap);
        break;
      }
      logits = chat_feed(tr, &h, P, m);
      if (!logits) { r.failed = 1; break; } // client gone mid-feed
      n_calls = chat_reply(tr, tk, sp, &h, logits, &ended, &gen, calls);
    }
    for (int i = 0; i < n_calls; i++) json_free(calls[i]); // unfinished calls (limit / no room): the text stands
    n_calls = 0;
    free(prefix.buf);
  }
  g_sink = NULL;
  if (hb_on) {
    hb_stop = 1;
    pthread_join(hbt, NULL);
    r.hb_stop = NULL;
    if (hb_failed) r.failed = 1;
  }
  S->n = h.n;
  long t2 = time_in_ms();
  if (r.stop_hit) { // the reply was cut inside the text: no calls
    for (int i = 0; i < n_calls; i++) json_free(calls[i]);
    n_calls = 0;
  }
  const char *finish = n_calls ? "tool_calls" : (ended || r.stop_hit) ? "stop" : "length";
  if (n_calls) { // text around tool calls is mostly whitespace
    while (r.content.len > 0 && isspace((unsigned char)r.content.buf[r.content.len - 1])) r.content.buf[--r.content.len] = '\0';
  }
  // the tool calls as OpenAI JSON
  SBuf tcj = {0};
  sb_puts(&tcj, "[");
  for (int i = 0; i < n_calls; i++) {
    char cid[40];
    snprintf(cid, sizeof cid, "call_%08x%08x", (unsigned)rand(), (unsigned)rand());
    JNode *params = json_get(calls[i], "parameters");
    SBuf args = {0};
    if (params) json_write(&args, params, -1, 0); else sb_puts(&args, "{}");
    char hd[160];
    snprintf(hd, sizeof hd, "%s{\"index\": %d, \"id\": \"%s\", \"type\": \"function\", \"function\": {\"name\": ", i ? ", " : "", i, cid);
    sb_puts(&tcj, hd);
    json_write_string(&tcj, json_get(calls[i], "name")->str);
    sb_puts(&tcj, ", \"arguments\": ");
    json_write_string(&tcj, args.buf);
    sb_puts(&tcj, "}}");
    free(args.buf);
    json_free(calls[i]);
  }
  sb_puts(&tcj, "]");
  char usage[256];
  snprintf(usage, sizeof usage, "{\"prompt_tokens\": %d, \"completion_tokens\": %d, \"total_tokens\": %d, "
           "\"prompt_tokens_details\": {\"cached_tokens\": %d}}", np, gen, np + gen, reuse);

  if (!r.stream) { utf8_clean(r.content.buf); utf8_clean(r.reasoning.buf); }
  if (r.stream) {
    srv_flush(&r, 1, 1);
    srv_flush(&r, 0, 1);
    SBuf b = {0};
    if (n_calls) {
      srv_chunk_head(&r, &b);
      sb_puts(&b, ", \"choices\": [{\"index\": 0, \"delta\": {\"tool_calls\": ");
      sb_puts(&b, tcj.buf);
      sb_puts(&b, "}, \"finish_reason\": null}]}\n\n");
    }
    srv_chunk_head(&r, &b);
    sb_puts(&b, ", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"");
    sb_puts(&b, finish);
    sb_puts(&b, "\"}]}\n\n");
    if (include_usage) {
      srv_chunk_head(&r, &b);
      sb_puts(&b, ", \"choices\": [], \"usage\": ");
      sb_puts(&b, usage);
      sb_puts(&b, "}\n\n");
    }
    sb_puts(&b, "data: [DONE]\n\n");
    srv_write(&r, b.buf, b.len);
    free(b.buf);
  } else {
    SBuf b = {0};
    sb_puts(&b, "{\"id\": \"");
    sb_puts(&b, r.id);
    char hd[128];
    snprintf(hd, sizeof hd, "\", \"object\": \"chat.completion\", \"created\": %ld, \"model\": ", r.created);
    sb_puts(&b, hd);
    json_write_string(&b, SRV_MODEL);
    sb_puts(&b, ", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": ");
    if (n_calls && r.content.len == 0) sb_puts(&b, "null");
    else json_write_string(&b, r.content.buf);
    if (r.reasoning.len) { sb_puts(&b, ", \"reasoning_content\": "); json_write_string(&b, r.reasoning.buf); }
    if (n_calls) { sb_puts(&b, ", \"tool_calls\": "); sb_puts(&b, tcj.buf); }
    sb_puts(&b, "}, \"finish_reason\": \"");
    sb_puts(&b, finish);
    sb_puts(&b, "\"}], \"usage\": ");
    sb_puts(&b, usage);
    sb_puts(&b, "}");
    srv_respond(fd, 200, "application/json", b.buf);
    free(b.buf);
  }
  SRV_REQUESTS++; SRV_PROMPT_TOKENS += np; SRV_COMPLETION_TOKENS += gen; SRV_CACHE_TOKENS += reuse;
  if (!r.failed) srv_metrics_record(r.t_first ? r.t_first - t_req : 0, (double)(t2 - t1), gen);
  const double pre_tps = (np - reuse) * 1000.0 / (t1 - t0 > 0 ? t1 - t0 : 1);
  const double gen_tps = gen * 1000.0 / (t2 - t1 > 0 ? t2 - t1 : 1);
  const long ttft_ms = r.t_first ? r.t_first - t_req : -1;
  fprintf(stderr, "[server] prompt %d tok (cached %d) %.0f tok/s | reply %d tok %.1f tok/s | %s%s%s"
                  " | restore %ld ms | prefill %ld ms | ttft %ld ms\n",
          np, reuse, pre_tps, gen, gen_tps, finish, r.stream ? ", stream" : "",
          r.failed ? ", client disconnected" : "", t_restore, t1 - t0, ttft_ms);
  srv_log_json("request", S->id, np, reuse, gen, t1 - t0, ttft_ms, finish, r.stream, r.failed, pre_tps, gen_tps);
  srv_trace("request_end", S->id, gen, t2 - t_req);
  if (S != &g_fallback && r.content.buf) { // durable record + restorable state (best effort)
    if (!r.failed) srv_journal(S, body, np, gen, reuse, finish);
    // a snapshot costs seconds on a big session: throttle it; the memory snapshot makes the next
    // session swap a memcpy, the on-disk dump (written after the connection closes) survives restarts
    long now = time(NULL);
    if (S->n > 0 && (S->last_dump == 0 || S->n - S->dumped_n >= 2048 || now - S->last_dump >= 30)) {
      long sv0 = time_in_ms();
      int ok = srv_snap_take(tr, &S->snap, S->n);
      long sv = time_in_ms() - sv0;
      if (ok) fprintf(stderr, "[server] session %s: in-memory snapshot %d tok in %ld ms\n", S->id, S->n, sv);
      srv_snap_budget(tr, S, g_live);
      if (SRV_SESS_DIR) g_pending_dump = S;
    }
  }
  free(tcj.buf);
done:
  free(r.content.buf);
  free(r.reasoning.buf);
  free(P);
  if (g_tools == &rt) json_free(rt.root);
  g_tools = NULL;
  sp->temperature = temp0;
  sp->topp = topp0;
  sp->min_p = minp0;
  sp->presence_penalty = pp0;
  sp->frequency_penalty = fp0;
  sp->gram_mode = gram0;
  lora_set_active_ptr(lora0);
  THINK = think0;
  json_free(req);
}

// read one HTTP request; returns 0 on a malformed / oversized request (already answered);
// *sess (optional) receives the client's session header
static int srv_read(int fd, char *method, char *path, char **body, int *authorized, char *sess, size_t sesslen) {
  SBuf b = {0};
  char chunk[65536];
  char *hend = NULL;
  while (!hend) {
    ssize_t k = recv(fd, chunk, sizeof chunk, 0);
    if (k <= 0) { free(b.buf); return 0; }
    sb_putn(&b, chunk, k);
    hend = strstr(b.buf, "\r\n\r\n");
    if (!hend && b.len > (1 << 16)) { srv_error(fd, 413, "invalid_request_error", "headers too large"); free(b.buf); return 0; }
  }
  *hend = '\0';
  size_t hlen = hend - b.buf + 4;
  if (sscanf(b.buf, "%15s %511s", method, path) != 2) { free(b.buf); return 0; }
  long clen = 0;
  int expect = 0;
  *authorized = SRV_KEY == NULL;
  if (sess) sess[0] = '\0';
  for (char *line = strstr(b.buf, "\r\n"); line; line = strstr(line, "\r\n")) {
    line += 2;
    if (!strncasecmp(line, "Content-Length:", 15)) clen = atol(line + 15);
    else if (!strncasecmp(line, "Expect:", 7) && strstr(line, "100-continue")) expect = 1;
    else if (SRV_KEY && !strncasecmp(line, "Authorization:", 14)) {
      const char *v = line + 14;
      while (*v == ' ') v++;
      if (!strncasecmp(v, "Bearer ", 7)) v += 7;
      size_t kl = strlen(SRV_KEY);
      if (!strncmp(v, SRV_KEY, kl) && (v[kl] == '\r' || v[kl] == '\0')) *authorized = 1;
    } else if (sess && sess[0] == '\0') {
      const char *sh = NULL;
      if (!strncasecmp(line, "x-opencode-session-id:", 22)) sh = line + 22;
      else if (!strncasecmp(line, "x-session-id:", 13)) sh = line + 13;
      else if (!strncasecmp(line, "x-conversation-id:", 18)) sh = line + 18;
      if (sh) {
        while (*sh == ' ') sh++;
        size_t n = strcspn(sh, "\r\n");
        if (n >= sesslen) n = sesslen - 1;
        memcpy(sess, sh, n);
        sess[n] = '\0';
      }
    }
  }
  if (clen < 0 || clen > SRV_MAX_BODY) { srv_error(fd, 413, "invalid_request_error", "request body too large"); free(b.buf); return 0; }
  if (expect) { SrvReq r = {.fd = fd}; srv_write(&r, "HTTP/1.1 100 Continue\r\n\r\n", 25); }
  char *bd = malloc(clen + 1);
  size_t have = b.len - hlen;
  if (have > (size_t)clen) have = clen;
  memcpy(bd, b.buf + hlen, have);
  free(b.buf);
  while (have < (size_t)clen) {
    ssize_t k = recv(fd, bd + have, clen - have, 0);
    if (k <= 0) { free(bd); return 0; }
    have += k;
  }
  bd[clen] = '\0';
  *body = bd;
  return 1;
}

static void server_serial(Transformer *tr, Tokenizer *tk, Sampler *sp) {
  signal(SIGPIPE, SIG_IGN);
  SRV_STARTED = time(NULL); SRV_STOP = 0; SRV_LS = -1;
  srv_install_stop();
  init_special_tokens(tk);
  int ls = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(SRV_PORT)};
  if (inet_pton(AF_INET, SRV_HOST, &a.sin_addr) != 1) { fprintf(stderr, "bad host %s (IPv4 address expected)\n", SRV_HOST); exit(EXIT_FAILURE); }
  if (bind(ls, (struct sockaddr *)&a, sizeof a) < 0 || listen(ls, 128) < 0) {
    fprintf(stderr, "cannot listen on %s:%d: %s\n", SRV_HOST, SRV_PORT, strerror(errno));
    exit(EXIT_FAILURE);
  }
  g_fallback.id[0] = '\0';
  g_fallback.cap = tr->config.seq_len;
  g_fallback.tok = malloc((size_t)tr->config.seq_len * sizeof(int));
  if (SRV_SESS_DIR && SRV_SESS_DIR[0]) { // make the sessions directory, list what is on disk
    if (mkdir(SRV_SESS_DIR, 0755) != 0 && errno != EEXIST)
      fprintf(stderr, "[server] warning: cannot create %s: %s\n", SRV_SESS_DIR, strerror(errno));
    DIR *d = opendir(SRV_SESS_DIR);
    int nfiles = 0;
    if (d) {
      struct dirent *e;
      while ((e = readdir(d))) {
        if (strstr(e->d_name, ".bin") && strncmp(e->d_name, ".sys-", 5)) nfiles++;
        if (!strncmp(e->d_name, ".sys-", 5) && g_nsessions < SRV_MAX_SESS + SRV_MAX_SYS) {
          char path[1200];
          snprintf(path, sizeof path, "%s/%s", SRV_SESS_DIR, e->d_name);
          int *tok = malloc((size_t)tr->config.seq_len * sizeof(int));
          int n = sess_read(tr, tok, tr->config.seq_len, path); // a persisted system prefix
          if (n >= SRV_SYS_MIN) {
            SrvSys *slot = srv_sys_slot();
            srv_snap_free(&slot->snap);
            free(slot->tok);
            slot->tok = tok;
            slot->n = n;
            srv_snap_take(tr, &slot->snap, n);
            fprintf(stderr, "[server] system prefix: %d tokens loaded from %s\n", n, e->d_name);
            tok = NULL;
          }
          free(tok);
        }
      }
      closedir(d);
    }
    fprintf(stderr, "[server] sessions in %s: %d state file%s on disk\n", SRV_SESS_DIR, nfiles, nfiles == 1 ? "" : "s");
    srv_pref_load(tr);
  }
  fprintf(stderr, "[server] model %s, context %d, listening on http://%s:%d/v1%s\n", SRV_MODEL, tr->config.seq_len, SRV_HOST,
          SRV_PORT, SRV_KEY ? " (API key required)" : "");
  SRV_LS = ls;
  while (!SRV_STOP) {
    int fd = accept(ls, NULL, NULL);
    if (fd < 0) { if (SRV_STOP) break; continue; }
    struct timeval tv = {.tv_sec = 60};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    char method[16], path[512], *body = NULL, shead[80];
    int authorized = 0;
    if (srv_read(fd, method, path, &body, &authorized, shead, sizeof shead)) {
      char *q = strchr(path, '?');
      if (q) *q = '\0';
      if (!strcmp(method, "OPTIONS")) {
        const char *h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: Authorization, Content-Type\r\nConnection: close\r\n\r\n";
        SrvReq r = {.fd = fd};
        srv_write(&r, h, strlen(h));
      } else if (!strcmp(path, "/health")) {
        srv_respond(fd, 200, "application/json", "{\"status\": \"ok\"}");
      } else if (!authorized) {
        srv_error(fd, 401, "invalid_request_error", "invalid API key");
      } else if (srv_tito(fd, tk, method, path, body)) {
        // handled
      } else if (!strcmp(method, "GET") && !strcmp(path, "/metrics")) {
        SBuf b = {0};
        srv_metrics_json(&b, 0, 0);
        srv_respond(fd, 200, "application/json", b.buf);
        free(b.buf);
      } else if (!strcmp(method, "GET") && (!strcmp(path, "/v1/models") || !strcmp(path, "/models"))) {
        SBuf b = {0};
        sb_puts(&b, "{\"object\": \"list\", \"data\": [{\"id\": ");
        json_write_string(&b, SRV_MODEL);
        char t[160];
        snprintf(t, sizeof t, ", \"object\": \"model\", \"created\": %ld, \"owned_by\": \"numallama\", \"context_length\": %d}]}",
                 (long)time(NULL), tr->config.seq_len);
        sb_puts(&b, t);
        srv_respond(fd, 200, "application/json", b.buf);
        free(b.buf);
      } else if (!strcmp(method, "GET") && !strcmp(path, "/v1/sessions")) { // known sessions + what is on disk
        SBuf b = {0};
        sb_puts(&b, "{\"object\": \"list\", \"data\": [");
        int first = 1;
        for (int i = 0; i < g_nsessions; i++) {
          if (!first) sb_puts(&b, ", ");
          sb_puts(&b, "{\"id\": ");
          json_write_string(&b, g_sessions[i].id);
          char it[64];
          snprintf(it, sizeof it, ", \"tokens\": %d, \"live\": %s}", g_sessions[i].n, g_sessions[i].live ? "true" : "false");
          sb_puts(&b, it);
          first = 0;
        }
        if (SRV_SESS_DIR) {
          DIR *d = opendir(SRV_SESS_DIR);
          if (d) {
            struct dirent *e;
            while ((e = readdir(d))) {
              if (strncmp(e->d_name, ".sys-", 5) == 0) continue; // system-prefix slots are not sessions
              char *dot = strstr(e->d_name, ".bin");
              if (!dot || dot[4] != '\0') continue;
              char id[72];
              snprintf(id, sizeof id, "%.*s", (int)(dot - e->d_name), e->d_name);
              int known = 0;
              for (int i = 0; i < g_nsessions; i++) known |= !strcmp(g_sessions[i].id, id);
              if (known) continue;
              if (!first) sb_puts(&b, ", ");
              sb_puts(&b, "{\"id\": ");
              json_write_string(&b, id);
              sb_puts(&b, ", \"tokens\": 0, \"live\": false, \"on_disk\": true}");
              first = 0;
            }
            closedir(d);
          }
        }
        sb_puts(&b, "]}");
        srv_respond(fd, 200, "application/json", b.buf);
        free(b.buf);
      } else if (!strcmp(method, "POST") && (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"))) {
        srv_chat(tr, tk, sp, shead, fd, body);
      } else {
        srv_error(fd, 404, "invalid_request_error", "unknown endpoint");
      }
    }
    free(body);
    shutdown(fd, SHUT_WR);
    close(fd);
    if (g_pending_dump) { // the client is gone: now spend the seconds a state dump takes
      SrvSession *S = g_pending_dump;
      g_pending_dump = NULL;
      char path[1200];
      snprintf(path, sizeof path, "%s/%s.bin", SRV_SESS_DIR, S->id);
      struct statvfs vfs;
      int low = statvfs(SRV_SESS_DIR, &vfs) == 0 &&
                (uint64_t)vfs.f_bavail * vfs.f_frsize < sess_dump_bytes(tr, S->n) * 5 / 4;
      if (low) {
        fprintf(stderr, "[server] session %s: %.1f GB dump skipped (disk full)\n", S->id, sess_dump_bytes(tr, S->n) / 1e9);
      } else {
        long d0 = time_in_ms();
        int okw = sess_write(tr, S->tok, S->n, path);
        S->last_dump = time(NULL);
        S->dumped_n = okw ? S->n : 0;
        fprintf(stderr, "[server] session %s: state %d tok%s in %.2fs\n", S->id, S->n, okw ? " saved" : " NOT saved",
                (time_in_ms() - d0) / 1000.0);
      }
    }
  }
}
