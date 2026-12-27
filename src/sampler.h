// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
  float prob;
  int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
  int vocab_size;
  ProbIndex *probindex; // buffer used in top-p sampling
  float temperature;
  float topp;
  float min_p; // drop tokens below min_p * max probability (0 = off)
  float presence_penalty, frequency_penalty; // applied to tokens already generated (temperature > 0)
  uint8_t *seen;    // vocab: token appeared in this completion
  uint16_t *freq;   // vocab: its count (saturating)
  unsigned long long rng_state;
  Tokenizer *tk;    // tokenizer for grammar-constrained decoding (optional)
  int gram_mode;    // 0 = off, 1 = JSON value
  int g_state, g_sp, g_key, g_esc, g_kind, g_litp, g_ns;
  char g_stack[32];
} Sampler;

int sample_argmax(float *probabilities, int n) {
  // return the index that has the highest probability
  int max_i = 0;
  float max_p = probabilities[0];
  for (int i = 1; i < n; i++) {
    if (probabilities[i] > max_p) {
      max_i = i;
      max_p = probabilities[i];
    }
  }
  return max_i;
}

int sample_mult(float *probabilities, int n, float coin) {
  // sample index from probabilities (they must sum to 1!)
  // coin is a random number in [0, 1), usually from random_f32()
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += probabilities[i];
    if (coin < cdf) {
      return i;
    }
  }
  return n - 1; // in case of rounding errors
}

int compare(const void *a, const void *b) {
  ProbIndex *a_ = (ProbIndex *)a;
  ProbIndex *b_ = (ProbIndex *)b;
  if (a_->prob > b_->prob)
    return -1;
  if (a_->prob < b_->prob)
    return 1;
  return 0;
}

int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin) {
  // top-p sampling (or "nucleus sampling") samples from the smallest set of
  // tokens that exceed probability topp. This way we never sample tokens that
  // have very low probabilities and are less likely to go "off the rails".
  // coin is a random number in [0, 1), usually from random_f32()

  int n0 = 0;
  // quicksort indices in descending order of probabilities
  // values smaller than (1 - topp) / (n - 1) cannot be part of the result
  // so for efficiency we crop these out as candidates before sorting
  const float cutoff = (1.0f - topp) / (n - 1);
  for (int i = 0; i < n; i++) {
    if (probabilities[i] >= cutoff) {
      probindex[n0].index = i;
      probindex[n0].prob = probabilities[i];
      n0++;
    }
  }
  qsort(probindex, n0, sizeof(ProbIndex), compare);

  // truncate the list where cumulative probability exceeds topp
  float cumulative_prob = 0.0f;
  int last_idx = n0 - 1; // in case of rounding errors consider all elements
  for (int i = 0; i < n0; i++) {
    cumulative_prob += probindex[i].prob;
    if (cumulative_prob > topp) {
      last_idx = i;
      break; // we've exceeded topp by including last_idx
    }
  }

  // sample from the truncated list
  float r = coin * cumulative_prob;
  float cdf = 0.0f;
  for (int i = 0; i <= last_idx; i++) {
    cdf += probindex[i].prob;
    if (r < cdf) {
      return probindex[i].index;
    }
  }
  return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler *sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
  sampler->vocab_size = vocab_size;
  sampler->temperature = temperature;
  sampler->topp = topp;
  sampler->min_p = 0.0f;
  sampler->presence_penalty = sampler->frequency_penalty = 0.0f;
  sampler->seen = calloc((size_t)vocab_size, 1);
  sampler->freq = calloc((size_t)vocab_size, 2);
  sampler->rng_state = rng_seed;
  sampler->tk = NULL;
  sampler->gram_mode = 0;
  sampler->g_state = sampler->g_sp = sampler->g_key = 0;
  // buffer only used with nucleus sampling; may not need but it's ~small
  sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler *sampler) { free(sampler->probindex); free(sampler->seen); free(sampler->freq); }

// a new completion: the penalties only count the tokens generated in it
static void sampler_reset(Sampler *s) {
  if (s->seen) memset(s->seen, 0, (size_t)s->vocab_size);
  if (s->freq) memset(s->freq, 0, (size_t)s->vocab_size * sizeof(uint16_t));
  s->g_state = s->g_sp = s->g_key = s->g_esc = s->g_kind = s->g_litp = s->g_ns = 0;
  if (s->gram_mode == 1) s->g_state = 12; // GS_ROOT: json_object must start with '{'
}

// ---- JSON grammar constraint (optional response_format: json_object/json_schema) ----
enum { GS_VALUE, GS_ARR_FIRST, GS_ARR_NEXT, GS_ARR_COMMA, GS_OBJ_FIRST, GS_OBJ_KEY,
       GS_OBJ_COLON, GS_OBJ_COMMA, GS_STR, GS_NUM, GS_LIT, GS_DONE };
typedef struct {
  int state, sp, key, esc, kind, litp, ns;
  char stack[32];
} GSt;
static inline int g_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
static inline int g_hex(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
static void g_finish(GSt *g) {
  if (g->sp <= 0) { g->state = GS_DONE; return; }
  g->state = g->stack[g->sp - 1] == '[' ? GS_ARR_COMMA : GS_OBJ_COMMA;
}
static int g_num_done(int ns) { return ns == 2 || ns == 3 || ns == 5 || ns == 8; }
static int g_char(GSt *g, char c) {
  static const char *lits[3] = {"true", "false", "null"};
  static const int llens[3] = {4, 5, 4};
  int reprocess = 0;
  if (g->state == GS_STR) {
    unsigned char uc = (unsigned char)c;
    if (g->esc >= 2) { if (!g_hex(c)) return 0; g->esc = g->esc == 2 ? 0 : g->esc - 1; return 1; }
    if (g->esc == 1) {
      if (c == 'u') { g->esc = 5; return 1; }
      if (strchr("\"\\/bfnrt", c)) { g->esc = 0; return 1; }
      return 0;
    }
    if (c == '\\') { g->esc = 1; return 1; }
    if (c == '"') { g->state = g->key ? GS_OBJ_COLON : GS_VALUE; if (!g->key) g_finish(g); return 1; }
    if (uc < 0x20) return 0;
    return 1;
  }
  if (g->state == GS_LIT) {
    const char *t = lits[g->kind];
    if (g->litp >= llens[g->kind] || c != t[g->litp]) return 0;
    g->litp++;
    if (g->litp == llens[g->kind]) { g_finish(g); }
    return 1;
  }
  if (g->state == GS_NUM) {
    int ns = g->ns;
    if (ns == 0 || ns == 1) {
      if (c >= '0' && c <= '9') {
        if (ns == 0 && c == '0') g->ns = 2;
        else { g->ns = 3; }
        return 1;
      }
    } else if (ns == 2) {
      if (c == '.') { g->ns = 4; return 1; }
      if (c == 'e' || c == 'E') { g->ns = 6; return 1; }
    } else if (ns == 3) {
      if (c >= '0' && c <= '9') return 1;
      if (c == '.') { g->ns = 4; return 1; }
      if (c == 'e' || c == 'E') { g->ns = 6; return 1; }
    } else if (ns == 4) {
      if (c >= '0' && c <= '9') { g->ns = 5; return 1; }
    } else if (ns == 5) {
      if (c >= '0' && c <= '9') return 1;
      if (c == 'e' || c == 'E') { g->ns = 6; return 1; }
    } else if (ns == 6) {
      if (c == '+' || c == '-') { g->ns = 7; return 1; }
      if (c >= '0' && c <= '9') { g->ns = 8; return 1; }
    } else if (ns == 7) {
      if (c >= '0' && c <= '9') { g->ns = 8; return 1; }
    } else if (ns == 8) {
      if (c >= '0' && c <= '9') return 1;
    }
    if (g_num_done(ns) && (g_ws(c) || c == ',' || c == '}' || c == ']')) {
      g->ns = 0;
      g_finish(g);
      reprocess = 1;
      goto again;
    }
    return 0;
  }
  if (g->state == 12) {
    if (c != '{' || g->sp >= 32) return 0;
    g->stack[g->sp++] = '{'; g->state = GS_OBJ_FIRST; return 1;
  }
  if (g_ws(c)) return 1;
  if (g->state == GS_DONE) return 0;
  switch (g->state) {
    case GS_VALUE:
    case GS_ARR_FIRST:
    case GS_ARR_NEXT:
      if (g->state == GS_ARR_FIRST && c == ']') {
        if (g->sp <= 0) return 0;
        g->sp--; g_finish(g); return 1;
      }
      if (c == '{') {
        if (g->sp >= 32) return 0;
        g->stack[g->sp++] = '{'; g->state = GS_OBJ_FIRST; return 1;
      }
      if (c == '[') {
        if (g->sp >= 32) return 0;
        g->stack[g->sp++] = '['; g->state = GS_ARR_FIRST; return 1;
      }
      if (c == '"') { g->state = GS_STR; g->key = 0; g->esc = 0; return 1; }
      if (c == '-' || (c >= '0' && c <= '9')) {
        g->state = GS_NUM; g->ns = 0;
        if (c == '-') g->ns = 1;
        else g->ns = c == '0' ? 2 : 3;
        return 1;
      }
      if (c == 't') { g->state = GS_LIT; g->kind = 0; g->litp = 1; return 1; }
      if (c == 'f') { g->state = GS_LIT; g->kind = 1; g->litp = 1; return 1; }
      if (c == 'n') { g->state = GS_LIT; g->kind = 2; g->litp = 1; return 1; }
      return 0;
    case GS_OBJ_FIRST:
      if (c == '}') {
        if (g->sp <= 0) return 0;
        g->sp--; g_finish(g); return 1;
      }
      if (c == '"') { g->state = GS_STR; g->key = 1; g->esc = 0; return 1; }
      return 0;
    case GS_OBJ_KEY:
      if (c == '"') { g->state = GS_STR; g->key = 1; g->esc = 0; return 1; }
      return 0;
    case GS_OBJ_COLON:
      if (c != ':') return 0;
      g->state = GS_VALUE; return 1;
    case GS_OBJ_COMMA:
      if (c == ',') { g->state = GS_OBJ_KEY; return 1; }
      if (c == '}') {
        if (g->sp <= 0) return 0;
        g->sp--; g_finish(g); return 1;
      }
      return 0;
    case GS_ARR_COMMA:
      if (c == ',') { g->state = GS_ARR_NEXT; return 1; }
      if (c == ']') {
        if (g->sp <= 0) return 0;
        g->sp--; g_finish(g); return 1;
      }
      return 0;
    default:
      return 0;
  }
again:
  if (reprocess) return g_char(g, c);
  return 1;
}
static void g_clone(GSt *g, const Sampler *s) {
  g->state = s->g_state; g->sp = s->g_sp; g->key = s->g_key; g->esc = s->g_esc;
  g->kind = s->g_kind; g->litp = s->g_litp; g->ns = s->g_ns;
  memcpy(g->stack, s->g_stack, (size_t)(g->sp > 0 ? g->sp : 0));
}
static void g_push(Sampler *s, const GSt *g) {
  s->g_state = g->state; s->g_sp = g->sp; s->g_key = g->key; s->g_esc = g->esc;
  s->g_kind = g->kind; s->g_litp = g->litp; s->g_ns = g->ns;
  memcpy(s->g_stack, g->stack, (size_t)(g->sp > 0 ? g->sp : 0));
}
static int g_special(const char *p) {
  if (!p) return 0;
  return !strcmp(p, "<|im_end|>") || !strcmp(p, "<|endoftext|>") || !strcmp(p, "<|end_of_text|>") ||
         !strcmp(p, "<|eot_id|>") || !strcmp(p, "<|eom_id|>") || !strcmp(p, "</s>");
}
static int g_token(Sampler *s, const char *piece, GSt *out) {
  GSt g; g_clone(&g, s);
  if (!piece) return 0;
  for (const unsigned char *p = (const unsigned char *)piece; *p; p++)
    if (!g_char(&g, (char)*p)) return 0;
  if (out) *out = g;
  return 1;
}
static void grammar_mask(Sampler *s, float *logits) {
  if (!s->gram_mode || !s->tk) return;
  int allowed = 0, first = -1;
  float firstv = 0.0f;
  for (int i = 0; i < s->vocab_size; i++) {
    char *piece = decode(s->tk, -1, i);
    if (g_special(piece) || (piece[0] && g_token(s, piece, NULL))) { allowed++; continue; }
    if (first < 0) { first = i; firstv = logits[i]; }
    logits[i] = -INFINITY;
  }
  if (!allowed && first >= 0) logits[first] = firstv;
}
static void grammar_advance(Sampler *s, int token) {
  if (!s->gram_mode || !s->tk) return;
  char *piece = decode(s->tk, -1, token);
  if (g_special(piece)) return;
  GSt g;
  if (g_token(s, piece, &g)) g_push(s, &g);
}
static void sampler_grammar(Sampler *s, int mode) {
  s->gram_mode = mode;
  s->g_state = s->g_sp = s->g_key = s->g_esc = s->g_kind = s->g_litp = s->g_ns = 0;
  if (mode == 1) s->g_state = 12; // json_object must start with '{'
}

static void sampler_note(Sampler *s, int tok) {
  if (!s->seen || tok < 0 || tok >= s->vocab_size) return;
  s->seen[tok] = 1;
  if (s->freq[tok] < 0xffff) s->freq[tok]++;
}
// before the softmax: subtract the penalties of the tokens already seen (greedy stays penalty-free)
static void sampler_penalize(Sampler *s, float *logits) {
  if (!s->seen || (s->presence_penalty == 0.0f && s->frequency_penalty == 0.0f)) return;
  for (int i = 0; i < s->vocab_size; i++)
    if (s->seen[i]) logits[i] -= s->presence_penalty + s->frequency_penalty * s->freq[i];
}

unsigned int random_u32(unsigned long long *state) {
  // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
  *state ^= *state >> 12;
  *state ^= *state << 25;
  *state ^= *state >> 27;
  return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
  return (random_u32(state) >> 8) / 16777216.0f;
}

/* Parallel sampling on the thread pool (the vocabulary is 128-152k entries: a serial softmax +
 * nucleus scan cost ~1.3 ms per token, more than 5% of a 30B-A3B decode step). Every thread takes a
 * static slice of the logits: (1) its max and sum of exp((l - max) / T) (or its argmax), barrier,
 * (2) the global max M and normalizer Z (online-softmax merge), and the slice's nucleus candidates
 * l >= M + T * ln(cutoff * Z), i.e. probability >= (1 - topp) / (n - 1) exactly as in sample_topp.
 * Thread 0 then sorts the few candidates. Same distribution as the serial code. */
static struct {
  const float *l;
  int n;
  float T, lnc, lmin; // temperature, ln of the nucleus cutoff probability, ln(min_p)
  float *m, *z; // per-thread max / partial normalizer (stride 16: one cache line per thread)
  int *arg, *cnt;
  int *cand;    // candidate indices, thread t writes from the start of its slice
  float M, Z;
} SP;

static void sample_thread(int tid) {
  ThreadBuf *tb = &P.tb[tid];
  const int n = SP.n, nth = P.nth;
  const int i0 = (int)((long)n * tid / nth), i1 = (int)((long)n * (tid + 1) / nth);
  const float *l = SP.l;
  float m = -FLT_MAX;
  int am = i0;
  for (int i = i0; i < i1; i++) if (l[i] > m) { m = l[i]; am = i; }
  SP.m[tid * 16] = m;
  SP.arg[tid * 16] = am;
  if (SP.T > 0.0f) {
    const float it = 1.0f / SP.T;
    float z = 0.0f;
    for (int i = i0; i < i1; i++) z += expf((l[i] - m) * it);
    SP.z[tid * 16] = z;
  }
  barrier(tb);
  if (SP.T <= 0.0f) return;
  float M = -FLT_MAX, Z = 0.0f;
  for (int t = 0; t < nth; t++) M = SP.m[t * 16] > M ? SP.m[t * 16] : M;
  for (int t = 0; t < nth; t++) Z += SP.z[t * 16] * expf((SP.m[t * 16] - M) / SP.T);
  float thr = -INFINITY;
  if (SP.lnc > -INFINITY) thr = M + SP.T * (SP.lnc + logf(Z)); // absolute probability cutoff
  if (SP.lmin > -INFINITY) { // min_p is relative to the most likely token: p >= min_p * p_max
      float lm = M + SP.T * SP.lmin;
      if (lm > thr) thr = lm;
  }
  int c = 0;
  for (int i = i0; i < i1; i++) if (l[i] >= thr) SP.cand[i0 + c++] = i;
  SP.cnt[tid * 16] = c;
  if (tid == 0) { SP.M = M; SP.Z = Z; }
  barrier(tb);
}
// builds the sorted nucleus of logits / T (0 < topp < 1) in pi; returns its size (all candidates),
// sets *last (last index inside the nucleus) and *cum (its probability mass)
static int par_nucleus(Sampler *sp, const float *logits, ProbIndex *pi, int *last, float *cum) {
  int n = sp->vocab_size;
  if (!SP.m) {
    SP.m = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(float));
    SP.z = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(float));
    SP.arg = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(int));
    SP.cnt = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(int));
  }
  static int cand_n = 0;
  if (cand_n < n) { free(SP.cand); SP.cand = malloc((size_t)n * sizeof(int)); cand_n = n; }
  SP.l = logits; SP.n = n; SP.T = sp->temperature;
  // candidates: inside the top-p cutoff and above min_p * max probability
  SP.lnc = (sp->topp > 0 && sp->topp < 1) ? logf((1.0f - sp->topp) / (n - 1)) : -INFINITY;
  SP.lmin = sp->min_p > 0 ? logf(sp->min_p) : -INFINITY;
  if (!isfinite(SP.lnc) && !isfinite(SP.lmin)) SP.lnc = logf(1e-6f);
  P.mode = 4;
  wake_workers();
  sample_thread(0);
  P.mode = 0;
  int n0 = 0;
  const float iz = 1.0f / SP.Z;
  for (int t = 0; t < P.nth; t++) {
    int i0 = (int)((long)n * t / P.nth);
    for (int c = 0; c < SP.cnt[t * 16]; c++) {
      int i = SP.cand[i0 + c];
      pi[n0].index = i;
      pi[n0].prob = expf((logits[i] - SP.M) / SP.T) * iz;
      n0++;
    }
  }
  qsort(pi, n0, sizeof(ProbIndex), compare);
  float cp = 0.0f;
  int li = n0 - 1;
  if (sp->topp > 0 && sp->topp < 1)
    for (int i = 0; i < n0; i++) {
      cp += pi[i].prob;
      if (cp > sp->topp) { li = i; break; }
    }
  if (sp->min_p > 0 && n0 > 0) { // min-p: relative to the most likely token
    float pmax = pi[0].prob;
    while (li > 0 && pi[li].prob < sp->min_p * pmax) li--;
    cp = 0.0f;
    for (int i = 0; i <= li; i++) cp += pi[i].prob;
  } else if (!(sp->topp > 0 && sp->topp < 1)) {
    cp = 0.0f;
    for (int i = 0; i < n0; i++) cp += pi[i].prob;
  }
  *last = li;
  *cum = cp;
  return n0;
}
static int par_argmax(const float *logits, int n) {
  if (!SP.m) {
    SP.m = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(float));
    SP.z = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(float));
    SP.arg = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(int));
    SP.cnt = aligned_alloc(64, (size_t)P.nth * 16 * sizeof(int));
  }
  SP.l = logits; SP.n = n; SP.T = 0.0f;
  P.mode = 4;
  wake_workers();
  sample_thread(0);
  P.mode = 0;
  int best = SP.arg[0];
  float bm = SP.m[0];
  for (int t = 1; t < P.nth; t++) if (SP.m[t * 16] > bm) { bm = SP.m[t * 16]; best = SP.arg[t * 16]; } // first max, like sample_argmax
  return best;
}
static inline int pool_ready(void) { return P.nth > 1 && P.tb != NULL; }

int sample(Sampler *sampler, float *logits) {
  // sample the token given the logits and some hyperparameters
  int next;
  if (sampler->temperature > 0.0f) sampler_penalize(sampler, logits); // greedy stays penalty-free
  grammar_mask(sampler, logits);
  if (sampler->temperature == 0.0f && pool_ready()) { next = par_argmax(logits, sampler->vocab_size); grammar_advance(sampler, next); return next; }
  if (sampler->temperature > 0.0f && pool_ready() &&
      ((sampler->topp > 0 && sampler->topp < 1) || sampler->min_p > 0)) {
    int last;
    float cum;
    par_nucleus(sampler, logits, sampler->probindex, &last, &cum);
    float r = random_f32(&sampler->rng_state) * cum, cdf = 0.0f;
    for (int i = 0; i <= last; i++) {
      cdf += sampler->probindex[i].prob;
      if (r < cdf) { next = sampler->probindex[i].index; sampler_note(sampler, next); grammar_advance(sampler, next); return next; }
    }
    next = sampler->probindex[last].index; // in case of rounding errors
    sampler_note(sampler, next);
    grammar_advance(sampler, next);
    return next;
  }
  if (sampler->temperature == 0.0f) {
    // greedy argmax sampling: take the token with the highest probability
    next = sample_argmax(logits, sampler->vocab_size);
  } else {
    // apply the temperature to the logits
    for (int q = 0; q < sampler->vocab_size; q++) {
      logits[q] /= sampler->temperature;
    }
    // apply softmax to the logits to get the probabilities for next token
    softmax(logits, sampler->vocab_size);
    // flip a (float) coin (this is our source of entropy for sampling)
    float coin = random_f32(&sampler->rng_state);
    // we sample from this distribution to get the next token
    if (sampler->topp <= 0 || sampler->topp >= 1) {
      // simply sample from the predicted probability distribution
      next = sample_mult(logits, sampler->vocab_size, coin);
    } else {
      // top-p (nucleus) sampling, clamping the least likely tokens to zero
      next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
    }
  }
  if (sampler->temperature > 0.0f) sampler_note(sampler, next);
  grammar_advance(sampler, next);
  return next;
}

/* Speculative sampling with a deterministic draft token d (prompt lookup): returns d with
 * probability p(d) under the sampler's distribution (temperature + top-p), otherwise a sample from
 * that distribution with d removed. The output is distributed exactly like sample(). Greedy: argmax. */
int sample_draft(Sampler *sampler, float *logits, int d) {
  if (sampler->temperature == 0.0f) return pool_ready() ? par_argmax(logits, sampler->vocab_size) : sample_argmax(logits, sampler->vocab_size);
  sampler_penalize(sampler, logits);
  int n = sampler->vocab_size;
  ProbIndex *pi = sampler->probindex;
  int n0 = 0, last;
  float cum = 0.0f;
  if (pool_ready() && ((sampler->topp > 0 && sampler->topp < 1) || sampler->min_p > 0)) {
    par_nucleus(sampler, logits, pi, &last, &cum);
  } else if (sampler->topp <= 0 || sampler->topp >= 1) {
    for (int q = 0; q < n; q++) logits[q] /= sampler->temperature;
    softmax(logits, n);
    for (int i = 0; i < n; i++) { pi[n0].index = i; pi[n0].prob = logits[i]; n0++; }
    last = n0 - 1;
    cum = 1.0f;
  } else {
    for (int q = 0; q < n; q++) logits[q] /= sampler->temperature;
    softmax(logits, n);
    const float cutoff = (1.0f - sampler->topp) / (n - 1);
    for (int i = 0; i < n; i++)
      if (logits[i] >= cutoff) { pi[n0].index = i; pi[n0].prob = logits[i]; n0++; }
    qsort(pi, n0, sizeof(ProbIndex), compare);
    last = n0 - 1;
    for (int i = 0; i < n0; i++) {
      cum += pi[i].prob;
      if (cum > sampler->topp) { last = i; break; }
    }
  }
  float pd = 0.0f; // probability of d in the (truncated, renormalized) distribution
  for (int i = 0; i <= last; i++) if (pi[i].index == d) { pd = pi[i].prob / cum; break; }
  if (random_f32(&sampler->rng_state) < pd) { sampler_note(sampler, d); return d; }
  // rejected: sample from the distribution without d
  float rest = cum - pd * cum;
  float r = random_f32(&sampler->rng_state) * rest, cdf = 0.0f;
  int fallback = -1;
  for (int i = 0; i <= last; i++) {
    if (pi[i].index == d) continue;
    fallback = pi[i].index;
    cdf += pi[i].prob;
    if (r < cdf) { sampler_note(sampler, pi[i].index); return pi[i].index; }
  }
  fallback = fallback >= 0 ? fallback : d;
  sampler_note(sampler, fallback);
  return fallback;
}

/* Prompt lookup: find the most recent earlier occurrence of the last N tokens of hist (N = 4..2)
 * and propose the tokens that followed it. Returns the draft length. */
static int ngram_draft(const int *hist, int n, int *draft, int max_k) {
  for (int N = 4; N >= 2; N--) {
    if (n <= N) continue;
    const int *tail = hist + n - N;
    for (int s = n - N - 1; s >= 0; s--) { // most recent match first
      if (hist[s] != tail[0] || memcmp(hist + s, tail, N * sizeof(int)) != 0) continue;
      int k = 0;
      while (k < max_k && s + N + k < n) { draft[k] = hist[s + N + k]; k++; }
      if (k > 0) return k;
    }
  }
  return 0;
}

