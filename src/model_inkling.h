// Inkling-2-Mini forward, built in milestones. M1: embedding row, RMSNorm and the Q8 LM head.
// The rest of the layer math is added here as it is validated against the llama.cpp oracle.
static inline void ink_cache_free(void);

// Opt-in phase timing (INKLING_PROFILE=1), used to target the single-thread speed work.
static int INK_PROF = 0;
static double INK_PT[6];
static long INK_PN = 0;
static inline double ink_now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#ifdef _OPENMP
#include <omp.h>
#endif
static int INK_THREADS = 0; // 0: serial; set by inkling_run/server from -T, INKLING_THREADS or OMP_NUM_THREADS
static int INK_THREADS_REQ = 0; // -T (0 = auto)
static inline void inkling_attn_i8(float *out, const float *q, const int8_t *k, const uint16_t *ks,
                                   const int8_t *v, const uint16_t *vs, int hd, int pos, int window,
                                   const float *rel_bias, const float *r, const float *sink,
                                   int d_rel, int extent, float *scores);

static void inkling_threads_init(void) {
#ifdef _OPENMP
  // OMP_WAIT_POLICY/OMP_PROC_BIND are read by libgomp before this function; set them in the
  // environment (the README shows the measured combination) or use a re-exec tuning pass.
  const char *e = getenv("INKLING_THREADS");
  if (!e) e = getenv("OMP_NUM_THREADS");
  int t = INK_THREADS_REQ > 0 ? INK_THREADS_REQ : e ? atoi(e) : 0;
  if (t <= 0) t = omp_get_num_procs() < 32 ? omp_get_num_procs() : 32;
  INK_THREADS = t;
#else
  INK_THREADS = 1;
#endif
}
static void inkling_kv_init(void) {
  const char *e = getenv("INKLING_KV");
  INK_KV_I8 = e && (!strcmp(e, "i8") || !strcmp(e, "q8") || !strcmp(e, "1"));
}

// Row-parallel Inkling matmuls. Each output row is still produced by one thread with the same
// accumulation order, so placement changes speed, not logits. Small matrices stay serial.
static void ink_mm_q8(float *out, const int8_t *xq, const float *xs, const QuantizedTensor *w,
                      int n, int r0, int r1) {
  if (INK_THREADS > 1 && r1 - r0 >= 256) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS)
#endif
    for (int r = r0; r < r1; r += 4) {
      int e = r + 4 < r1 ? r + 4 : r1;
      matmul_rows_q8(out, xq, xs, w, n, r, e, NULL);
    }
    return;
  }
  matmul_rows_q8(out, xq, xs, w, n, r0, r1, NULL);
}
static void ink_mm_q4(float *out, const int8_t *xq, const float *xs, const QuantizedTensor *w,
                      int n, int r0, int r1) {
  if (INK_THREADS > 1 && r1 - r0 >= 256) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS)
#endif
    for (int r = r0; r < r1; r += 4) {
      int e = r + 4 < r1 ? r + 4 : r1;
      matmul_rows_q4(out, xq, xs, w, n, r, e, NULL);
    }
    return;
  }
  matmul_rows_q4(out, xq, xs, w, n, r0, r1, NULL);
}
static void ink_mm(float *out, const int8_t *xq, const float *xs, const QuantizedTensor *w,
                   int n, int r0, int r1) {
  if (w->bits == 4) ink_mm_q4(out, xq, xs, w, n, r0, r1);
  else ink_mm_q8(out, xq, xs, w, n, r0, r1);
}
// Batched prefill matmul: out[b*ldo + row] = W[row] . x_b for b in [0, B). Uses the dense
// 4-row x 8-token tiles: each weight block is read once per token tile. Row chunks are split
// across the Inkling OpenMP threads; B <= 1 falls back to the decode kernel.
static void __attribute__((unused)) ink_mm_batch(float *out, int ldo, const int8_t *xq, const float *xs, int B,
                         const QuantizedTensor *w, int n, int r0, int r1) {
  if (B <= 1) { ink_mm(out, xq, xs, w, n, r0, r1); return; }
  const int nth = INK_THREADS > 1 ? INK_THREADS : 1;
  const int nb = (r1 - r0) / 4;
  if (nth <= 1 || nb < 2) { matmul_rows_batch(out, ldo, xq, xs, B, w, n, r0, r1); return; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
  for (int t = 0; t < nth; t++) {
    const int b0 = (int)((long)nb * t / nth), b1 = (int)((long)nb * (t + 1) / nth);
    if (b0 == b1) continue;
    const int lo = r0 + 4 * b0, hi = t == nth - 1 ? r1 : r0 + 4 * b1;
    matmul_rows_batch(out, ldo, xq, xs, B, w, n, lo, hi);
  }
}
typedef struct {
  const InklingModel *m;
  QuantizedTensor unembed;
  int unembed_ready;
} InklingRuntime;

static inline int inkling_runtime_init(const InklingModel *m, InklingRuntime *r) {
  memset(r, 0, sizeof *r);
  r->m = m;
  const InkTensor *u = inkling_find(m, "unembed.weight");
  if (!u || !inkling_pack_2d(u, &r->unembed)) return 0;
  r->unembed_ready = 1;
  return 1;
}

static inline void inkling_runtime_free(InklingRuntime *r) {
  if (r->unembed_ready) inkling_pack_free(&r->unembed);
  ink_cache_free();
  memset(r, 0, sizeof *r);
}

// Q8 token embedding row (row-major q then f32 scales per 64 values)
static inline void inkling_embed_row(const InklingModel *m, int tok, float *dst) {
  const InkTensor *e = inkling_find(m, "embed.weight");
  const int dim = m->dim, ng = dim / GS;
  const int8_t *q = (const int8_t *)e->data;
  const float *s = (const float *)(q + (size_t)m->vocab * dim);
  for (int i = 0; i < dim; i++) dst[i] = q[(size_t)tok * dim + i] * s[(size_t)tok * ng + i / GS];
}

// weightless RMSNorm used by the depth mixer (eps 1e-6, as in the reference)
static inline void inkling_rms0(float *dst, const float *x, int n) {
  float ss = 0.0f;
  for (int i = 0; i < n; i++) ss += x[i] * x[i];
  float sc = 1.0f / sqrtf(ss / n + 1e-6f);
  for (int i = 0; i < n; i++) dst[i] = x[i] * sc;
}

// depth mix: states = [norm(blocks[nb-1]), ..., norm(blocks[0]), norm(cur)]; learned queries
// score all states, softmax over the depth, then mix the normalized states back.
static inline void inkling_mix(const float *const *blocks, int nb, const float *cur, const float *query,
                               int nq, float *out, int dim) {
  int ns = nb + 1;
  float *states = malloc((size_t)ns * dim * sizeof(float));
  float *sc = malloc((size_t)nq * ns * sizeof(float));
  for (int s = 0; s < nb; s++) inkling_rms0(states + (size_t)s * dim, blocks[nb - 1 - s], dim);
  inkling_rms0(states + (size_t)nb * dim, cur, dim);
  const float scale = 1.0f / sqrtf((float)dim);
  for (int q = 0; q < nq; q++) {
    const float *qv = query + (size_t)q * dim;
    for (int s = 0; s < ns; s++) {
      float v = 0.0f;
      for (int i = 0; i < dim; i++) v += states[(size_t)s * dim + i] * qv[i];
      sc[(size_t)q * ns + s] = v * scale;
    }
    float m = -FLT_MAX;
    for (int s = 0; s < ns; s++) m = sc[(size_t)q * ns + s] > m ? sc[(size_t)q * ns + s] : m;
    float z = 0.0f;
    for (int s = 0; s < ns; s++) { float e = expf(sc[(size_t)q * ns + s] - m); sc[(size_t)q * ns + s] = e; z += e; }
    for (int i = 0; i < dim; i++) out[(size_t)q * dim + i] = 0;
    for (int s = 0; s < ns; s++) {
      float w = sc[(size_t)q * ns + s] / z;
      for (int i = 0; i < dim; i++) out[(size_t)q * dim + i] += w * states[(size_t)s * dim + i];
    }
  }
  free(states); free(sc);
}

// One causal 4-tap short convolution step. hist is [channels][k-1] (oldest first), weight is
// [channels][k]; out[c] = sum_j x[j]*w[c][j] over the window past + current.
static inline void inkling_sconv(float *out, const float *cur, int ch, const float *w, float *hist, int k) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS > 1 ? INK_THREADS : 1) if(INK_THREADS > 1)
#endif
  for (int c = 0; c < ch; c++) {
    float *h = hist + (size_t)c * (k - 1);
    const float *wc = w + (size_t)c * k;
    float v = 0.0f;
    for (int j = 0; j < k - 1; j++) v += h[j] * wc[j];
    v += cur[c] * wc[k - 1];
    out[c] = v;
    for (int j = 0; j < k - 2; j++) h[j] = h[j + 1];
    h[k - 2] = cur[c];
  }
}

// Full-attention short conv: static_w is [k][channels] (tap-major, as stored in HF) and gets the
// reversed-tap order of the upstream conv1d, plus one input-dependent tap per lag and KV head.
static inline void inkling_sconv_full(float *out, const float *cur, int ch, const float *sw,
                                      const float *dyn, int nheads, float *hist, int k) {
  const int hd = ch / nheads;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS > 1 ? INK_THREADS : 1) if(INK_THREADS > 1)
#endif
  for (int c = 0; c < ch; c++) {
    float *h = hist + (size_t)c * (k - 1);
    float v = 0.0f;
    for (int j = 0; j < k - 1; j++) v += h[j] * sw[(size_t)(k - 1 - j) * ch + c];
    v += cur[c] * sw[c];
    for (int lag = 0; lag < k; lag++) {
      int xs = k - 1 - lag;
      float x = xs < k - 1 ? h[xs] : cur[c];
      v += x * dyn[(size_t)lag * nheads + c / hd];
    }
    out[c] = v;
    for (int j = 0; j < k - 2; j++) h[j] = h[j + 1];
    h[k - 2] = cur[c];
  }
}

// x * min(1, threshold/|x|), optionally after a per-element scale (L2 clip of a head)
static inline void inkling_clip(float *x, const float *scale, int n, float threshold) {
  float ss = 0.0f;
  for (int i = 0; i < n; i++) {
    if (scale) x[i] *= scale[i];
    ss += x[i] * x[i];
  }
  float norm = sqrtf(ss);
  if (norm > threshold) {
    float f = threshold / norm;
    for (int i = 0; i < n; i++) x[i] *= f;
  }
}

static inline void inkling_normw(float *o, const float *x, const float *w, int n, float eps) {
  float ss = 0.0f;
  for (int i = 0; i < n; i++) ss += x[i] * x[i];
  float sc = 1.0f / sqrtf(ss / n + eps);
  for (int i = 0; i < n; i++) o[i] = x[i] * sc * w[i];
}

static inline const InkTensor *ink_t(const InklingModel *m, int layer, const char *name) {
  char b[256];
  snprintf(b, sizeof b, "layers.%d.%s", layer, name);
  const InkTensor *t = inkling_find(m, b);
  if (!t) { fprintf(stderr, "missing tensor %s\n", b); exit(1); }
  return t;
}
static inline const float *ink_f32(const InklingModel *m, int layer, const char *name) {
  return (const float *)ink_t(m, layer, name)->data;
}
static inline QuantizedTensor ink_pack(const InklingModel *m, int layer, const char *name) {
  QuantizedTensor t;
  if (!inkling_pack_2d(ink_t(m, layer, name), &t)) { fprintf(stderr, "pack failed %s\n", name); exit(1); }
  return t;
}

static inline int inkling_pack_expert(const InkTensor *t, int e, QuantizedTensor *out);
typedef struct { char name[160]; QuantizedTensor t; } InkPackEntry;
static InkPackEntry **g_ink_packs; // stable entry pointers: realloc of this array must not move a tensor view
static int g_ink_npacks, g_ink_pcap;
static QuantizedTensor **g_ink_exp; // [layer][w13|w2][expert], direct lookup for routed experts
static size_t g_ink_bytes, g_ink_cap; // packed expert bytes; cap 0 = unlimited
static long *g_ink_use;              // LRU generation per expert slot
static size_t *g_ink_sz;             // packed bytes per slot
static InkPackEntry **g_ink_ent;     // owning entry, reused after eviction
static long g_ink_gen;
static int g_ink_cap_init;

static inline QuantizedTensor *ink_pack_cached(const InklingModel *m, int layer, const char *name) {
  char full[160];
  snprintf(full, sizeof full, "layers.%d.%s", layer, name);
  for (int i = 0; i < g_ink_npacks; i++) if (!strcmp(g_ink_packs[i]->name, full)) return &g_ink_packs[i]->t;
  if (g_ink_npacks == g_ink_pcap) {
    g_ink_pcap = g_ink_pcap ? g_ink_pcap * 2 : 64;
    g_ink_packs = realloc(g_ink_packs, (size_t)g_ink_pcap * sizeof(*g_ink_packs));
  }
  InkPackEntry *e = malloc(sizeof *e);
  if (!e) { fprintf(stderr, "OOM ink pack\n"); exit(1); }
  g_ink_packs[g_ink_npacks++] = e;
  snprintf(e->name, sizeof e->name, "%s", full);
  if (!inkling_pack_2d(ink_t(m, layer, name), &e->t)) { fprintf(stderr, "pack failed %s\n", full); exit(1); }
  return &e->t;
}
static inline QuantizedTensor *ink_pack_expert_cached(const InklingModel *m, int layer, const char *kind, int ex) {
  char full[160];
  snprintf(full, sizeof full, "layers.%d.mlp.experts.%s#%d", layer, kind, ex);
  for (int i = 0; i < g_ink_npacks; i++) if (!strcmp(g_ink_packs[i]->name, full)) return &g_ink_packs[i]->t;
  if (g_ink_npacks == g_ink_pcap) {
    g_ink_pcap = g_ink_pcap ? g_ink_pcap * 2 : 64;
    g_ink_packs = realloc(g_ink_packs, (size_t)g_ink_pcap * sizeof(*g_ink_packs));
  }
  InkPackEntry *e = malloc(sizeof *e);
  if (!e) { fprintf(stderr, "OOM ink pack\n"); exit(1); }
  g_ink_packs[g_ink_npacks++] = e;
  snprintf(e->name, sizeof e->name, "%s", full);
  char nm[96]; snprintf(nm, sizeof nm, "mlp.experts.%s", kind);
  if (!inkling_pack_expert(ink_t(m, layer, nm), ex, &e->t)) { fprintf(stderr, "pack failed %s\n", full); exit(1); }
  return &e->t;
}
// Pack the A routed experts of one layer/kind. Misses are packed in parallel: on a cold cache
// the first pass touches every expert of the model, and that copy dominated the first tokens.
static void ink_cache_cap(void) {
  if (g_ink_cap_init) return;
  g_ink_cap_init = 1;
  const char *e = getenv("INKLING_EXPERT_CACHE_MB");
  if (e) {
    long long mb = atoll(e);
    if (mb > 0) {
      g_ink_cap = (size_t)mb << 20;
      fprintf(stderr, "[inkling] expert cache cap %zu MB, overflow experts are packed per use\n", g_ink_cap >> 20);
    }
  }
}
// Pack the A routed experts of one layer/kind. Misses are packed in parallel. When the packed
// cache would exceed INKLING_EXPERT_CACHE_MB, the expert is packed into tmp[] and freed by the
// caller after this layer instead of being retained: bounded RAM, slower repeated use.
static void ink_pack_experts(const InklingModel *m, int layer, const char *kind, const int *exs, int A,
                             QuantizedTensor **res, QuantizedTensor *tmp, int *ntmp) {
  if (!g_ink_exp) {
    const size_t n_exp = (size_t)m->phys_layers * 2 * m->experts;
    g_ink_exp = calloc(n_exp, sizeof *g_ink_exp);
    g_ink_use = calloc(n_exp, sizeof *g_ink_use);
    g_ink_sz = calloc(n_exp, sizeof *g_ink_sz);
    g_ink_ent = calloc(n_exp, sizeof *g_ink_ent);
    if (!g_ink_exp || !g_ink_use || !g_ink_sz || !g_ink_ent) { fprintf(stderr, "OOM ink expert cache\n"); exit(1); }
  }
  ink_cache_cap();
  const InkTensor *t = ink_t(m, layer, kind[1] == '2' ? "mlp.experts.w2" : "mlp.experts.w13");
  const size_t stride = t->bytes / (size_t)t->dims[0];
  const int kd = kind[1] == '2'; // w13 = 0, w2 = 1
  const long gen = g_ink_gen; // one generation per MoE layer: w13 and w2 entries stay protected
  int miss[64], nm = 0;
  for (int i = 0; i < A; i++) {
    const size_t idx = ((size_t)layer * 2 + kd) * m->experts + exs[i];
    if (g_ink_exp[idx]) { g_ink_use[idx] = gen; res[i] = g_ink_exp[idx]; continue; }
    size_t reuse = SIZE_MAX;
    if (g_ink_cap && g_ink_bytes + stride > g_ink_cap) { // evict the least recently used expert
      // The current layer's entries carry `gen`, so w2 packing can never free a w13 tensor that
      // this MoE call still needs.
      long best = 0;
      for (size_t j = 0; j < (size_t)m->phys_layers * 2 * m->experts; j++)
        if (g_ink_use[j] > 0 && g_ink_use[j] < gen && (!best || g_ink_use[j] < best)) { best = g_ink_use[j]; reuse = j; }
    }
    InkPackEntry *reuse_e = NULL;
    if (reuse != SIZE_MAX) { // evict the LRU expert, reuse its entry struct
      reuse_e = g_ink_ent[reuse];
      inkling_pack_free(&reuse_e->t);
      g_ink_bytes -= g_ink_sz[reuse];
      g_ink_exp[reuse] = NULL; g_ink_use[reuse] = 0; g_ink_sz[reuse] = 0; g_ink_ent[reuse] = NULL;
    }
    if (reuse_e || !g_ink_cap || g_ink_bytes + stride <= g_ink_cap) {
      InkPackEntry *e = reuse_e;
      if (!e) {
        if (g_ink_npacks == g_ink_pcap) {
          g_ink_pcap = g_ink_pcap ? g_ink_pcap * 2 : 64;
          g_ink_packs = realloc(g_ink_packs, (size_t)g_ink_pcap * sizeof(*g_ink_packs));
        }
        e = malloc(sizeof *e);
        if (!e) { fprintf(stderr, "OOM ink pack\n"); exit(1); }
        memset(e, 0, sizeof *e);
        g_ink_packs[g_ink_npacks++] = e;
      }
      snprintf(e->name, sizeof e->name, "layers.%d.mlp.experts.%s#%d", layer, kind, exs[i]);
      g_ink_exp[idx] = &e->t; g_ink_ent[idx] = e; g_ink_use[idx] = gen; g_ink_sz[idx] = stride;
      res[i] = &e->t;
      g_ink_bytes += stride;
    } else {
      res[i] = &tmp[(*ntmp)++];
    }
    miss[nm++] = i;
  }
  if (!nm) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS > 1 ? INK_THREADS : 1) if(INK_THREADS > 1 && nm > 1)
#endif
  for (int k = 0; k < nm; k++) {
    int i = miss[k];
    if (!inkling_pack_expert(t, exs[i], res[i])) { fprintf(stderr, "pack failed expert %d\n", exs[i]); exit(1); }
  }
}
static inline void ink_cache_free(void) {
  for (int i = 0; i < g_ink_npacks; i++) { inkling_pack_free(&g_ink_packs[i]->t); free(g_ink_packs[i]); }
  free(g_ink_packs); free(g_ink_exp); free(g_ink_use); free(g_ink_sz); free(g_ink_ent);
  g_ink_packs = NULL; g_ink_exp = NULL; g_ink_use = NULL; g_ink_sz = NULL; g_ink_ent = NULL;
  g_ink_npacks = g_ink_pcap = 0; g_ink_bytes = 0; g_ink_gen = 0;
}

static inline void inkling_attn(float *out, const float *q, const float *k, const float *v,
                                int hd, int pos, int window, const float *rel_bias, const float *r,
                                const float *sink, int d_rel, int extent, float *scores);
static inline void inkling_moe(const InklingModel *m, int layer, const float *x, float *out);

// Loop control: gate = rms_norm([cur; msg]); out = cur - tanh(Wf gate)*cur + tanh(Wg gate)*msg.
static inline void inkling_control(const InklingModel *m, int layer, int ctrl, const float *cur,
                                   const float *msg, float *out) {
  static const char *cn[4] = {"attn", "k", "v", "mlp"};
  const int dim = m->dim, rank = m->gate_rank;
  char nm[128];
  float *cat = malloc((size_t)2 * dim * sizeof(float));
  memcpy(cat, cur, (size_t)dim * sizeof(float));
  memcpy(cat + dim, msg, (size_t)dim * sizeof(float));
  inkling_rms0(cat, cat, 2 * dim);
  int8_t *cq = malloc(2 * dim); float *cs = malloc((size_t)(2 * dim / GS) * sizeof(float));
  quantize_vec(cq, cs, cat, 2 * dim);
  snprintf(nm, sizeof nm, "controllers.%s.down_weight", cn[ctrl]);
  QuantizedTensor *wd = ink_pack_cached(m, layer, nm);
  float *g = malloc((size_t)rank * sizeof(float));
  ink_mm_q8(g, cq, cs, wd, 2 * dim, 0, rank);
  int8_t *gq = malloc(rank); float *gs = malloc((size_t)(rank / GS) * sizeof(float));
  quantize_vec(gq, gs, g, rank);
  snprintf(nm, sizeof nm, "controllers.%s.gain_weight", cn[ctrl]);
  QuantizedTensor *wg = ink_pack_cached(m, layer, nm);
  snprintf(nm, sizeof nm, "controllers.%s.forget_weight", cn[ctrl]);
  QuantizedTensor *wf = ink_pack_cached(m, layer, nm);
  float *gain = malloc((size_t)dim * sizeof(float)), *forget = malloc((size_t)dim * sizeof(float));
  ink_mm_q8(gain, gq, gs, wg, rank, 0, dim);
  ink_mm_q8(forget, gq, gs, wf, rank, 0, dim);
  for (int i = 0; i < dim; i++) {
    float gg = tanhf(gain[i]), ff = tanhf(forget[i]);
    out[i] = cur[i] - ff * cur[i] + gg * msg[i];
  }
  free(cat); free(cq); free(cs); free(g); free(gq); free(gs); free(gain); free(forget);
}

// One SWA layer (no loop messages). Query positions are stored in state->kf/vf at `slot,pos`;
// `ip` is the visit index used for the 6-layer attention-residual blocks.
static inline void inkling_layer_swa(const InklingModel *m, InklingState *s, int layer, int slot, int ip,
                                     int pos, const float *cur, const float *attn_query, const float *ffn_query,
                                     float **blocks, int *nblocks, int *balloc, float *blockmem, int full,
                                     const float *messages, float *out) {
  const int dim = m->dim, heads = m->heads, kvh_n = m->kv_heads, hd = m->head_dim;
  const int kvd = kvh_n * hd, qd = heads * hd, k = m->conv_k, drel = m->d_rel, ext = m->rel_extent;
  const float inv_post = 1.0f / sqrtf((float)k + 1.0f);
  const float inv_conv = full ? 1.0f / sqrtf((float)2 * k + 1.0f) : inv_post;
  const int nq = full ? 3 : 1;
  float *inpSA = malloc((size_t)dim * sizeof(float));
  memcpy(inpSA, cur, (size_t)dim * sizeof(float));
  float *in = malloc((size_t)3 * dim * sizeof(float));
  if (attn_query) {
    float *mix = malloc((size_t)nq * dim * sizeof(float));
    inkling_mix((const float *const *)blocks, *nblocks, cur, attn_query, nq, mix, dim);
    for (int j = 0; j < nq; j++) memcpy(in + (size_t)j * dim, mix + (size_t)j * dim, (size_t)dim * sizeof(float));
    for (int j = nq; j < 3; j++) memcpy(in + (size_t)j * dim, in, (size_t)dim * sizeof(float));
    free(mix);
  } else for (int j = 0; j < 3; j++) memcpy(in + (size_t)j * dim, cur, (size_t)dim * sizeof(float));
  if (messages) {
    float *c = malloc((size_t)dim * sizeof(float));
    for (int j = 0; j < 3; j++) {
      inkling_control(m, layer, j, in + (size_t)j * dim, messages + (size_t)j * dim, c);
      memcpy(in + (size_t)j * dim, c, (size_t)dim * sizeof(float));
    }
    free(c);
  }
  const int sep = full || messages;
  const int nin = sep ? 3 : 1;
  float *xn = malloc((size_t)3 * dim * sizeof(float));
  int8_t *xq[3]; float *xs[3];
  for (int j = 0; j < nin; j++) {
    const char *wn = full ? (j == 0 ? "q_input_norm.weight" : j == 1 ? "k_input_norm.weight" : "v_input_norm.weight")
                          : "attn_norm.weight";
    inkling_normw(xn + (size_t)j * dim, in + (size_t)j * dim, ink_f32(m, layer, wn), dim, m->eps);
    xq[j] = malloc(dim); xs[j] = malloc((size_t)(dim / GS) * sizeof(float));
    quantize_vec(xq[j], xs[j], xn + (size_t)j * dim, dim);
  }
  for (int j = nin; j < 3; j++) { xq[j] = xq[0]; xs[j] = xs[0]; }
  float *q = malloc((size_t)qd * sizeof(float)), *kr = malloc((size_t)kvd * sizeof(float));
  float *vr = malloc((size_t)kvd * sizeof(float)), *r = malloc((size_t)(heads * drel) * sizeof(float));
  float *gate = malloc((size_t)qd * sizeof(float)), *sink = malloc((size_t)heads * sizeof(float));
  QuantizedTensor *wq = ink_pack_cached(m, layer, "attn.wq_du.weight");
  QuantizedTensor *wk = ink_pack_cached(m, layer, "attn.wk_dv.weight");
  QuantizedTensor *wv = ink_pack_cached(m, layer, "attn.wv_dv.weight");
  QuantizedTensor *wr = ink_pack_cached(m, layer, "attn.wr_du.weight");
  QuantizedTensor *wg = ink_pack_cached(m, layer, "attn.gate_attn.weight");
  QuantizedTensor *ws = ink_pack_cached(m, layer, "attn.attn_sink_proj.weight");
  ink_mm_q8(q, xq[0], xs[0], wq, dim, 0, qd);
  ink_mm_q8(kr, xq[1], xs[1], wk, dim, 0, kvd);
  ink_mm_q8(vr, xq[2], xs[2], wv, dim, 0, kvd);
  ink_mm_q8(r, xq[0], xs[0], wr, dim, 0, heads * drel);
  ink_mm_q8(gate, xq[0], xs[0], wg, dim, 0, qd);
  ink_mm_q8(sink, xq[0], xs[0], ws, dim, 0, heads);

  float *hist = s->conv + (size_t)slot * (2 * kvd + 2 * dim) * (k - 1);
  float *kc = malloc((size_t)kvd * sizeof(float)), *vc = malloc((size_t)kvd * sizeof(float));
  if (full) {
    QuantizedTensor *kp = ink_pack_cached(m, layer, "attn.k_sconv.weight_proj");
    QuantizedTensor *vp = ink_pack_cached(m, layer, "attn.v_sconv.weight_proj");
    float *dk = malloc((size_t)k * kvh_n * sizeof(float)), *dv = malloc((size_t)k * kvh_n * sizeof(float));
    ink_mm_q8(dk, xq[1], xs[1], kp, dim, 0, k * kvh_n);
    ink_mm_q8(dv, xq[2], xs[2], vp, dim, 0, k * kvh_n);
    inkling_sconv_full(kc, kr, kvd, ink_f32(m, layer, "attn.k_sconv.static_w"), dk, kvh_n, hist, k);
    inkling_sconv_full(vc, vr, kvd, ink_f32(m, layer, "attn.v_sconv.static_w"), dv, kvh_n,
                       hist + (size_t)kvd * (k - 1), k);
    free(dk); free(dv);
  } else {
    inkling_sconv(kc, kr, kvd, ink_f32(m, layer, "attn.k_sconv.weight"), hist, k);
    inkling_sconv(vc, vr, kvd, ink_f32(m, layer, "attn.v_sconv.weight"), hist + (size_t)kvd * (k - 1), k);
  }
  for (int i = 0; i < kvd; i++) { kr[i] = (kr[i] + kc[i]) * inv_conv; vr[i] = (vr[i] + vc[i]) * inv_conv; }
  free(kc); free(vc);
  for (int j = 0; j < nin; j++) { free(xq[j]); free(xs[j]); }

  const float *qclip = ink_f32(m, layer, "attn.q_l2_clip.scale");
  const float *rclip = ink_f32(m, layer, "attn.rel_l2_clip.scale");
  for (int h = 0; h < heads; h++) inkling_clip(q + (size_t)h * hd, qclip + (size_t)h * hd, hd, m->qk_clip);
  for (int g = 0; g < kvh_n; g++) {
    inkling_clip(kr + (size_t)g * hd, NULL, hd, m->qk_clip);
    inkling_rms0(vr + (size_t)g * hd, vr + (size_t)g * hd, hd);
  }
  for (int h = 0; h < heads; h++) inkling_clip(r + (size_t)h * drel, rclip + (size_t)h * drel, drel, m->rel_clip);
  if (full) {
    float tau = 1.0f + m->log_alpha * logf(fmaxf(1.0f, (pos + 1) / m->log_floor));
    for (int i = 0; i < qd; i++) q[i] *= tau;
    for (int i = 0; i < heads * drel; i++) r[i] *= tau;
  }

  const size_t slot_row = (size_t)slot * kvd * s->ctx;
  if (INK_KV_I8) {
    for (int g = 0; g < kvh_n; g++) {
      size_t off = slot_row + ((size_t)g * s->ctx + pos) * hd;
      kv_store_row(s->kq + off, s->ks + off / GS, kr + (size_t)g * hd, hd);
      kv_store_row(s->vq + off, s->vs + off / GS, vr + (size_t)g * hd, hd);
    }
  } else {
    float *kbase = s->kf + slot_row;
    float *vbase = s->vf + slot_row;
    for (int g = 0; g < kvh_n; g++) {
      memcpy(kbase + ((size_t)g * s->ctx + pos) * hd, kr + (size_t)g * hd, (size_t)hd * sizeof(float));
      memcpy(vbase + ((size_t)g * s->ctx + pos) * hd, vr + (size_t)g * hd, (size_t)hd * sizeof(float));
    }
  }
  const float *rb = ink_f32(m, layer, "attn.rel_logits_proj.proj");
  float *att = malloc((size_t)qd * sizeof(float));
  float *scores = malloc((size_t)heads * s->ctx * sizeof(float));
  const int window = (m->local_mask >> layer) & 1 ? m->window : 0;
  const int kv_per = heads / kvh_n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS > 1 ? INK_THREADS : 1) if(INK_THREADS > 1)
#endif
  for (int h = 0; h < heads; h++) {
    int g = h / kv_per;
    if (INK_KV_I8) {
      size_t off = slot_row + (size_t)g * s->ctx * hd;
      inkling_attn_i8(att + (size_t)h * hd, q + (size_t)h * hd, s->kq + off, s->ks + off / GS,
                      s->vq + off, s->vs + off / GS, hd, pos, window, rb, r + (size_t)h * drel,
                      sink + h, drel, ext, scores + (size_t)h * s->ctx);
    } else {
      float *kbase = s->kf + slot_row, *vbase = s->vf + slot_row;
      inkling_attn(att + (size_t)h * hd, q + (size_t)h * hd, kbase + (size_t)g * s->ctx * hd,
                   vbase + (size_t)g * s->ctx * hd, hd, pos, window, rb, r + (size_t)h * drel,
                   sink + h, drel, ext, scores + (size_t)h * s->ctx);
    }
  }
  free(scores);
  for (int i = 0; i < qd; i++) att[i] *= 1.0f / (1.0f + expf(-gate[i]));

  int8_t *aq = malloc(qd); float *as = malloc((size_t)(qd / GS) * sizeof(float));
  quantize_vec(aq, as, att, qd);
  QuantizedTensor *wo = ink_pack_cached(m, layer, "attn.wo_ud.weight");
  float *woo = malloc((size_t)dim * sizeof(float));
  ink_mm_q8(woo, aq, as, wo, qd, 0, dim);
  free(aq); free(as); free(att); free(q); free(kr); free(vr); free(r); free(gate); free(sink);

  float *post = malloc((size_t)dim * sizeof(float));
  inkling_sconv(post, woo, dim, ink_f32(m, layer, "attn_sconv.weight"), hist + (size_t)2 * kvd * (k - 1), k);
  for (int i = 0; i < dim; i++) woo[i] = (woo[i] + post[i]) * inv_post;
  if (ip % m->res_block == 0) {
    int bi = *balloc;
    memcpy(blockmem + (size_t)bi * dim, inpSA, (size_t)dim * sizeof(float));
    blocks[*nblocks] = blockmem + (size_t)bi * dim;
    (*nblocks)++; (*balloc)++;
    memcpy(out, woo, (size_t)dim * sizeof(float));
  } else {
    for (int i = 0; i < dim; i++) out[i] = inpSA[i] + woo[i];
  }
  free(woo); free(inpSA); free(in);

  float *ffn_inp = malloc((size_t)dim * sizeof(float));
  memcpy(ffn_inp, out, (size_t)dim * sizeof(float));
  float *mix = malloc((size_t)dim * sizeof(float));
  inkling_mix((const float *const *)blocks, *nblocks, out, ffn_query, 1, mix, dim);
  float *fmix = mix, *ctrl = NULL;
  if (messages) {
    ctrl = malloc((size_t)dim * sizeof(float));
    inkling_control(m, layer, 3, mix, messages + (size_t)3 * dim, ctrl);
    fmix = ctrl;
  }
  inkling_normw(xn, fmix, ink_f32(m, layer, "mlp_norm.weight"), dim, m->eps);
  free(ctrl);
  float *moe = malloc((size_t)dim * sizeof(float));
  inkling_moe(m, layer, xn, moe);
  inkling_sconv(post, moe, dim, ink_f32(m, layer, "mlp_sconv.weight"), hist + (size_t)(2 * kvd + dim) * (k - 1), k);
  for (int i = 0; i < dim; i++) out[i] = ffn_inp[i] + (moe[i] + post[i]) * inv_post;
  free(ffn_inp); free(mix); free(moe); free(post); free(xn);
}

// Attention for one query token and one head. K/V rows are f32 [kv_head][pos][hd]; the relative
// bias is [d_rel][extent], r is [heads][d_rel], sink is [heads]. score = q.k/sqrt(hd) +
// bias[head][pos-t] - sink[head]; the denominator includes the zero sink: 1 + sum exp(score).
static inline void inkling_attn(float *out, const float *q, const float *k, const float *v,
                                int hd, int pos, int window, const float *rel_bias, const float *r,
                                const float *sink, int d_rel, int extent, float *scores) {
  const float scale = 1.0f / sqrtf((float)hd);
  int t0 = 0;
  if (window > 0 && pos - t0 + 1 > window) t0 = pos - window + 1;
  float m = 0.0f; // the zero sink logit participates in the max/normalizer
  for (int t = t0; t <= pos; t++) {
    const float *kt = k + (size_t)t * hd;
    float s = 0.0f;
    for (int i = 0; i < hd; i++) s += q[i] * kt[i];
    s *= scale;
    int d = pos - t;
    if (rel_bias && d < extent) {
      float b = 0.0f;
      for (int j = 0; j < d_rel; j++) b += r[j] * rel_bias[(size_t)j * extent + d];
      s += b;
    }
    if (sink) s -= sink[0];
    scores[t - t0] = s;
    m = s > m ? s : m;
  }
  float z = expf(-m); // the zero sink logit
  for (int t = t0; t <= pos; t++) { float e = expf(scores[t - t0] - m); scores[t - t0] = e; z += e; }
  for (int i = 0; i < hd; i++) out[i] = 0;
  for (int t = t0; t <= pos; t++) {
    float w = scores[t - t0] / z;
    const float *vt = v + (size_t)t * hd;
    for (int i = 0; i < hd; i++) out[i] += w * vt[i];
  }
}

// The same relative-bias/sink attention with K/V rows from the i8 slot cache.
static inline void inkling_attn_i8(float *out, const float *q, const int8_t *k, const uint16_t *ks,
                                   const int8_t *v, const uint16_t *vs, int hd, int pos, int window,
                                   const float *rel_bias, const float *r, const float *sink,
                                   int d_rel, int extent, float *scores) {
  const float scale = 1.0f / sqrtf((float)hd);
  int8_t qq[hd];
  float qs[hd / GS];
  quantize_vec(qq, qs, q, hd);
  int t0 = 0;
  if (window > 0 && pos - t0 + 1 > window) t0 = pos - window + 1;
  float m = 0.0f;
  for (int t = t0; t <= pos; t++) {
    float s = kv_dot_q8(qq, qs, k + (size_t)t * hd, ks + (size_t)t * (hd / GS), hd) * scale;
    int d = pos - t;
    if (rel_bias && d < extent) {
      float b = 0.0f;
      for (int j = 0; j < d_rel; j++) b += r[j] * rel_bias[(size_t)j * extent + d];
      s += b;
    }
    if (sink) s -= sink[0];
    scores[t - t0] = s;
    m = s > m ? s : m;
  }
  float z = expf(-m);
  for (int t = t0; t <= pos; t++) { float e = expf(scores[t - t0] - m); scores[t - t0] = e; z += e; }
  for (int i = 0; i < hd; i++) out[i] = 0;
  for (int t = t0; t <= pos; t++)
    kv_axpy_i8(out, scores[t - t0] / z, v + (size_t)t * hd, vs + (size_t)t * (hd / GS), hd);
}

static inline int inkling_pack_expert(const InkTensor *t, int e, QuantizedTensor *out) {
  size_t stride = t->bytes / t->dims[0];
  InkTensor v = *t;
  v.ndim = 2; v.dims[0] = t->dims[1]; v.dims[1] = t->dims[2];
  v.data = (char *)t->data + (size_t)e * stride;
  v.bytes = stride;
  return inkling_pack_2d(&v, out);
}

// MoE: sigmoid router, top-8 selection (with the learned bias used only for selection), weights
// normalized and scaled by route_scale, situ(gate,up) with the 4/25 softcaps, Q4 experts.
// noinline: moving this loop into the OpenMP outlined body otherwise changes the compiler's
// reassociation of `a * b * w`; the separate function keeps the serial rounding byte-identical.
static __attribute__((noinline)) void ink_moe_act(float *ai, const float *gi, int inter, float w,
                                                 float gate_softcap, float up_softcap) {
  for (int j = 0; j < inter; j++) {
    // the source w13 rows are interleaved [gate_j, up_j]; the upstream converter blocks them
    float g = gi[2 * j], u = gi[2 * j + 1];
    float a = gate_softcap * tanhf(g / gate_softcap) / (1.0f + expf(-g));
    float b = up_softcap > 0 ? up_softcap * tanhf(u / up_softcap) : u;
    ai[j] = a * b * w;
  }
}
static inline void inkling_moe(const InklingModel *m, int layer, const float *x, float *out) {
  char nm[96];
  snprintf(nm, sizeof nm, "layers.%d.mlp.gate.bias", layer);
  const InkTensor *rb = inkling_find(m, nm);
  const int E = m->experts, A = m->active, dim = m->dim, inter = m->inter;
  float *logits = malloc((size_t)E * sizeof(float));
  float *sel = malloc((size_t)E * sizeof(float));
  int *top = malloc((size_t)E * sizeof(int));
  QuantizedTensor *rq = ink_pack_cached(m, layer, "mlp.gate.weight");
  int8_t *xq = malloc(dim); float *xs = malloc((size_t)(dim / GS) * sizeof(float));
  quantize_vec(xq, xs, x, dim);
  ink_mm_q8(logits, xq, xs, rq, dim, 0, E);
  for (int e = 0; e < E; e++) {
    float p = 1.0f / (1.0f + expf(-logits[e]));
    logits[e] = p;
    sel[e] = p + (rb ? ((const float *)rb->data)[e] : 0.0f);
    top[e] = e;
  }
  for (int i = 0; i < A; i++) { // partial selection sort is enough (A = 8)
    int b = i;
    for (int j = i + 1; j < E; j++) if (sel[top[j]] > sel[top[b]]) b = j;
    int t = top[i]; top[i] = top[b]; top[b] = t;
  }
  float z = 0.0f;
  for (int i = 0; i < A; i++) z += logits[top[i]];
  if (z <= 0.0f) z = 1.0f;
  float *gh = malloc((size_t)A * 2 * inter * sizeof(float));
  float *act = malloc((size_t)A * inter * sizeof(float));
  int8_t *aq = malloc((size_t)A * inter);
  float *as = malloc((size_t)A * (inter / GS) * sizeof(float));
  float *o = malloc((size_t)A * dim * sizeof(float));
  QuantizedTensor *q13[64], *q2[64], tmp13[64], tmp2[64];
  int n13 = 0, n2 = 0;
  g_ink_gen++;
  ink_pack_experts(m, layer, "w13", top, A, q13, tmp13, &n13);
  ink_pack_experts(m, layer, "w2", top, A, q2, tmp2, &n2);
  for (int i = 0; i < A; i++)
    ink_mm(gh + (size_t)i * 2 * inter, xq, xs, q13[i], dim, 0, 2 * inter);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(INK_THREADS > 1 ? INK_THREADS : 1) if(INK_THREADS > 1)
#endif
  for (int i = 0; i < A; i++) {
    int e = top[i];
    float w = logits[e] / z * m->route_scale;
    float *ai = act + (size_t)i * inter;
    ink_moe_act(ai, gh + (size_t)i * 2 * inter, inter, w, m->gate_softcap, m->up_softcap);
    quantize_vec(aq + (size_t)i * inter, as + (size_t)i * (inter / GS), ai, inter);
  }
  for (int i = 0; i < A; i++)
    ink_mm(o + (size_t)i * dim, aq + (size_t)i * inter, as + (size_t)i * (inter / GS), q2[i], inter, 0, dim);
  for (int i = 0; i < n13; i++) inkling_pack_free(&tmp13[i]);
  for (int i = 0; i < n2; i++) inkling_pack_free(&tmp2[i]);
  for (int i = 0; i < dim; i++) out[i] = 0;
  for (int i = 0; i < A; i++)
    for (int j = 0; j < dim; j++) out[j] += o[(size_t)i * dim + j];
  free(logits); free(sel); free(top); free(act); free(gh); free(aq); free(as); free(o); free(xq); free(xs);
}

// Batched routed MoE for up to 8 prompt tokens: one router pass, each expert's w13/w2 matmuls
// see all tokens routed to it, and each position still accumulates its top-A experts in rank
// order. Falls back to the per-token path outside that range or if the model routes > 8 experts.
static void __attribute__((unused)) inkling_moe_batch(const InklingModel *m, int layer, const float *X, int P, float *Y) {
  const int A = m->active, dim = m->dim, inter = m->inter, E = m->experts;
  if (P <= 1 || P > 8 || A > 8) {
    for (int i = 0; i < P; i++) inkling_moe(m, layer, X + (size_t)i * dim, Y + (size_t)i * dim);
    return;
  }
  const int ngd = dim / GS, ngi = inter / GS;
  int8_t *xq = malloc((size_t)P * dim);
  float *xs = malloc((size_t)P * ngd * sizeof(float));
  for (int i = 0; i < P; i++) quantize_vec(xq + (size_t)i * dim, xs + (size_t)i * ngd, X + (size_t)i * dim, dim);
  QuantizedTensor *rq = ink_pack_cached(m, layer, "mlp.gate.weight");
  float *logits = malloc((size_t)P * E * sizeof(float));
  ink_mm_batch(logits, E, xq, xs, P, rq, dim, 0, E);
  char nm[96];
  snprintf(nm, sizeof nm, "layers.%d.mlp.gate.bias", layer);
  const InkTensor *rb = inkling_find(m, nm);
  const float *bias = rb ? (const float *)rb->data : NULL;
  int *top = malloc((size_t)P * A * sizeof(int));
  float *rw = malloc((size_t)P * A * sizeof(float));
  float *sel = malloc((size_t)E * sizeof(float));
  int *idx = malloc((size_t)E * sizeof(int));
  for (int i = 0; i < P; i++) {
    float *lg = logits + (size_t)i * E;
    for (int e = 0; e < E; e++) {
      float p = 1.0f / (1.0f + expf(-lg[e]));
      lg[e] = p;
      sel[e] = p + (bias ? bias[e] : 0.0f);
      idx[e] = e;
    }
    for (int a = 0; a < A; a++) { // same partial selection as inkling_moe
      int b = a;
      for (int j = a + 1; j < E; j++) if (sel[idx[j]] > sel[idx[b]]) b = j;
      int t = idx[a]; idx[a] = idx[b]; idx[b] = t;
    }
    float z = 0.0f;
    for (int a = 0; a < A; a++) z += lg[idx[a]];
    if (z <= 0.0f) z = 1.0f;
    for (int a = 0; a < A; a++) {
      top[(size_t)i * A + a] = idx[a];
      rw[(size_t)i * A + a] = lg[idx[a]] / z * m->route_scale;
    }
  }
  const int S = P * A;
  int *cnt = calloc((size_t)E, sizeof(int));
  int *off = malloc((size_t)(E + 1) * sizeof(int));
  int *cur = malloc((size_t)E * sizeof(int));
  int *list = malloc((size_t)S * sizeof(int));
  int *uniq = malloc((size_t)S * sizeof(int));
  for (int s = 0; s < S; s++) cnt[top[s]]++;
  off[0] = 0;
  for (int e = 0; e < E; e++) { off[e + 1] = off[e] + cnt[e]; cur[e] = off[e]; }
  int nu = 0;
  for (int e = 0; e < E; e++) if (cnt[e]) uniq[nu++] = e;
  for (int s = 0; s < S; s++) { int e = top[s]; list[cur[e]++] = s; }
  QuantizedTensor *q13[64], *q2[64], tmp13[64], tmp2[64];
  int n13 = 0, n2 = 0;
  g_ink_gen++;
  ink_pack_experts(m, layer, "w13", uniq, nu, q13, tmp13, &n13);
  ink_pack_experts(m, layer, "w2", uniq, nu, q2, tmp2, &n2);
  int8_t *gxq = malloc((size_t)P * dim);
  float *gxs = malloc((size_t)P * ngd * sizeof(float));
  float *gw = malloc((size_t)S * sizeof(float));
  int *gslot = malloc((size_t)S * sizeof(int));
  float *gh = malloc((size_t)P * 2 * inter * sizeof(float));
  float *act = malloc((size_t)P * inter * sizeof(float));
  int8_t *aq = malloc((size_t)P * inter);
  float *as = malloc((size_t)P * ngi * sizeof(float));
  float *o = malloc((size_t)P * dim * sizeof(float));
  float *contrib = malloc((size_t)S * dim * sizeof(float));
  for (int u = 0; u < nu; u++) {
    const int e = uniq[u], k = cnt[e];
    for (int t = 0; t < k; t++) {
      const int s = list[off[e] + t], i = s / A;
      memcpy(gxq + (size_t)t * dim, xq + (size_t)i * dim, (size_t)dim);
      memcpy(gxs + (size_t)t * ngd, xs + (size_t)i * ngd, (size_t)ngd * sizeof(float));
      gw[t] = rw[s];
      gslot[t] = s;
    }
    ink_mm_batch(gh, 2 * inter, gxq, gxs, k, q13[u], dim, 0, 2 * inter);
    for (int t = 0; t < k; t++) {
      ink_moe_act(act + (size_t)t * inter, gh + (size_t)t * 2 * inter, inter, gw[t], m->gate_softcap, m->up_softcap);
      quantize_vec(aq + (size_t)t * inter, as + (size_t)t * ngi, act + (size_t)t * inter, inter);
    }
    ink_mm_batch(o, dim, aq, as, k, q2[u], inter, 0, dim);
    for (int t = 0; t < k; t++) memcpy(contrib + (size_t)gslot[t] * dim, o + (size_t)t * dim, (size_t)dim * sizeof(float));
  }
  for (int i = 0; i < n13; i++) inkling_pack_free(&tmp13[i]);
  for (int i = 0; i < n2; i++) inkling_pack_free(&tmp2[i]);
  for (int i = 0; i < P; i++) {
    float *y = Y + (size_t)i * dim;
    for (int j = 0; j < dim; j++) y[j] = 0;
    for (int a = 0; a < A; a++) {
      const float *c = contrib + (size_t)(i * A + a) * dim;
      for (int j = 0; j < dim; j++) y[j] += c[j];
    }
  }
  free(xq); free(xs); free(logits); free(top); free(rw); free(sel); free(idx);
  free(cnt); free(off); free(cur); free(list); free(uniq);
  free(gxq); free(gxs); free(gw); free(gslot); free(gh); free(act); free(aq); free(as); free(o); free(contrib);
}

// LM head over the Q8 classifier, then the final logit softcap and the padded-vocab trim
static inline void inkling_lm_head(InklingRuntime *r, const float *hidden, float *logits);
static inline const float *inkling_aq(const InklingModel *m, int layer) {
  if (layer == 0) return NULL;
  char b[80];
  snprintf(b, sizeof b, "attn_res.attn_queries.%d", layer - 1);
  const InkTensor *t = inkling_find(m, b);
  if (!t) { fprintf(stderr, "missing %s\n", b); exit(1); }
  return (const float *)t->data;
}
static inline const float *inkling_fq(const InklingModel *m, int layer) {
  char b[80];
  snprintf(b, sizeof b, "attn_res.mlp_queries.%d", layer);
  const InkTensor *t = inkling_find(m, b);
  if (!t) { fprintf(stderr, "missing %s\n", b); exit(1); }
  return (const float *)t->data;
}

static inline void inkling_forward_token(const InklingModel *m, InklingState *s, InklingRuntime *r,
                                         int token, int pos, float *logits) {
  const int dim = m->dim;
  const double pk0 = INK_PROF ? ink_now_s() : 0.0;
  float *cur = malloc((size_t)dim * sizeof(float)), *next = malloc((size_t)dim * sizeof(float));
  float *pre = malloc((size_t)dim * sizeof(float)), *bankout = malloc((size_t)dim * sizeof(float));
  float *mix = malloc((size_t)dim * sizeof(float)), *outn = malloc((size_t)dim * sizeof(float));
  float **blocks = malloc(64 * sizeof(float *));
  float *blockmem = malloc((size_t)64 * dim * sizeof(float));
  int nb = 0, balloc = 0;
  inkling_embed_row(m, token, cur);
  inkling_normw(cur, cur, (const float *)inkling_find(m, "embed_norm.weight")->data, dim, m->eps);
  const double pk1 = INK_PROF ? ink_now_s() : 0.0;
  for (int l = 0; l < 6; l++) {
    int full = !((m->local_mask >> l) & 1);
    inkling_layer_swa(m, s, l, l, l, pos, cur, inkling_aq(m, l), inkling_fq(m, l),
                      blocks, &nb, &balloc, blockmem, full, NULL, next);
    float *t = cur; cur = next; next = t;
  }
  const double pk2 = INK_PROF ? ink_now_s() : 0.0;
  memcpy(pre, cur, (size_t)dim * sizeof(float));
  const int pre_nb = nb;
  float *bank[64];
  float *msgs = malloc((size_t)4 * dim * sizeof(float));
  float *msgq = malloc((size_t)4 * dim * sizeof(float));
  const InkTensor *cq = inkling_find(m, "middle_cycle_cross_pass_queries");
  const InkTensor *ckv = inkling_find(m, "middle_cycle_cross_pass_kv_queries");
  for (int pass = 0; pass < m->passes; pass++) {
    int nbank = 0;
    if (pass > 0) {
      for (int i = pre_nb + 1; i < nb; i++) bank[nbank++] = blocks[i];
      memcpy(bankout, cur, (size_t)dim * sizeof(float));
      memcpy(cur, pre, (size_t)dim * sizeof(float));
      nb = pre_nb;
    }
    for (int ip = m->loop_start; ip < m->loop_end; ip++) {
      int slot = pass == 0 ? ip : m->phys_layers + (pass - 1) * (m->loop_end - m->loop_start) + (ip - m->loop_start);
      const float *msg = NULL;
      if (pass > 0) {
        const float *q = (const float *)((const char *)cq->data + (size_t)(2 * (ip - m->loop_start)) * dim * 4);
        const float *kv = (const float *)((const char *)ckv->data + (size_t)(2 * (ip - m->loop_start)) * dim * 4);
        memcpy(msgq, q, (size_t)dim * sizeof(float));
        memcpy(msgq + dim, kv, (size_t)dim * sizeof(float));
        memcpy(msgq + 2 * dim, kv + dim, (size_t)dim * sizeof(float));
        memcpy(msgq + 3 * dim, q + dim, (size_t)dim * sizeof(float));
        inkling_mix((const float *const *)bank, nbank, bankout, msgq, 4, msgs, dim);
        msg = msgs;
      }
      int full = !((m->local_mask >> ip) & 1);
      inkling_layer_swa(m, s, ip, slot, ip, pos, cur, inkling_aq(m, ip), inkling_fq(m, ip),
                        blocks, &nb, &balloc, blockmem, full, msg, next);
      float *t = cur; cur = next; next = t;
    }
  }
  const double pk3 = INK_PROF ? ink_now_s() : 0.0;
  for (int l = m->loop_end; l < m->phys_layers; l++) {
    int full = !((m->local_mask >> l) & 1);
    inkling_layer_swa(m, s, l, l, l, pos, cur, inkling_aq(m, l), inkling_fq(m, l),
                      blocks, &nb, &balloc, blockmem, full, NULL, next);
    float *t = cur; cur = next; next = t;
  }
  const double pk4 = INK_PROF ? ink_now_s() : 0.0;
  double pk5 = pk4;
  if (logits) { // intermediate prompt tokens only need the recurrent/KV state, not the head
    inkling_mix((const float *const *)blocks, nb, cur, (const float *)inkling_find(m, "attn_res.output_query")->data,
                1, mix, dim);
    inkling_normw(outn, mix, (const float *)inkling_find(m, "norm.weight")->data, dim, m->eps);
    pk5 = INK_PROF ? ink_now_s() : 0.0;
    inkling_lm_head(r, outn, logits);
  }
  if (INK_PROF) {
    const double pk6 = ink_now_s();
    INK_PT[0] += pk1 - pk0; // embedding + alloc
    INK_PT[1] += pk2 - pk1; // prelude 0..5
    INK_PT[2] += pk3 - pk2; // loop core x passes
    INK_PT[3] += pk4 - pk3; // post 18..23
    INK_PT[4] += pk5 - pk4; // output mix/norm
    INK_PT[5] += pk6 - pk5; // LM head
    INK_PN++;
  }
  free(cur); free(next); free(pre); free(bankout); free(mix); free(outn); free(blocks); free(blockmem); free(msgs); free(msgq);
}

static inline void inkling_lm_head(InklingRuntime *r, const float *hidden, float *logits) {
  const InklingModel *m = r->m;
  int8_t *xq = malloc(m->dim);
  float *xs = malloc((size_t)(m->dim / GS) * sizeof(float));
  float *all = malloc((size_t)m->vocab * sizeof(float));
  quantize_vec(xq, xs, hidden, m->dim);
  ink_mm_q8(all, xq, xs, &r->unembed, m->dim, 0, m->vocab);
  const float cap = m->final_softcap;
  for (int i = 0; i < m->unpadded; i++) logits[i] = cap * tanhf(all[i] / cap);
  free(all); free(xs); free(xq);
}
