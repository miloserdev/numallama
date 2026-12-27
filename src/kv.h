// KV cache formats: f32 (default) and int8 with per-group scales (groups of GS values).
// The layout stays (layer, kv_head, pos, head_dim), so a head is one contiguous stream; the scales
// of a row are (head_dim / GS) floats, laid out the same way after the int8 blobs of a layer.
// Attention quantizes the query per head once and keeps the K/V rows quantized: scores are int8
// dot products (SDOT), V is accumulated with a folded scale, no dequantized copy is materialized.

enum { KV_F32 = 0, KV_I8 = 1, KV_Q4 = 2 };

static int KV_REQ = -1; // -1: take RUNQ_KV from the environment, else int8 (fallbacks below)
static int KV_SC_BF16 = -1; // i8 scales: 0 = fp16 (default), 1 = bf16 (RUNQ_KV_SCALE=bf16)
static inline int kv_sc_bf16(void) {
  if (KV_SC_BF16 < 0) {
    const char* se = getenv("RUNQ_KV_SCALE");
    KV_SC_BF16 = se && !strcmp(se, "bf16");
  }
  return KV_SC_BF16;
}

static int kv_type_parse(const char* s) {
  if (!s) return -1;
  if (!strcmp(s, "f32") || !strcmp(s, "fp32") || !strcmp(s, "0")) return KV_F32;
  if (!strcmp(s, "i8") || !strcmp(s, "q8") || !strcmp(s, "1")) return KV_I8;
  if (!strcmp(s, "q4") || !strcmp(s, "i4") || !strcmp(s, "2")) return KV_Q4;
  return -1;
}

static inline const char* kv_type_name(int t) { return t == KV_I8 ? "i8" : t == KV_Q4 ? "q4" : "f32"; }

// pick the cache format for one model; int8 is the default, f32 is the precision escape hatch.
// i8 needs head_dim % GS == 0 and is not used for GLM (MLA latent cache).
// q4 is implemented for hybrid full attention (head_dim % 32 == 0); other models fall back to i8.
static int kv_resolve(const Config* p) {
  (void)kv_sc_bf16();
  if (KV_REQ < 0) {
    const char* e = getenv("RUNQ_KV");
    int t = kv_type_parse(e);
    KV_REQ = t < 0 ? KV_I8 : t;
  }
  if (KV_REQ == KV_Q4 && (p->glm || p->head_dim % 32 != 0 || p->head_dim % GS != 0)) {
    fprintf(stderr, "[kv] q4 needs non-GLM model with head_dim %% 32 == 0 and %% %d == 0, using i8\n", GS);
    return p->head_dim % GS == 0 && !p->glm ? KV_I8 : KV_F32;
  }
  if (KV_REQ == KV_I8 && p->glm) {
    fprintf(stderr, "[kv] i8 is not supported for GLM (MLA latent cache), using f32\n");
    return KV_F32;
  }
  if (KV_REQ == KV_I8 && p->head_dim % GS != 0) {
    fprintf(stderr, "[kv] i8 needs head_dim %% %d == 0 (head_dim %d), using f32\n", GS, p->head_dim);
    return KV_F32;
  }
  return KV_REQ;
}

// Per-session caches are used by every node, but each KV head group is read by the node that runs
// its attention (node_groups). Bind those streams like the global cache, so a batched session does
// not pull all of its KV traffic through one node.
static void kv_cache_bind(const Config* p, KVCache* c) {
#if defined(__linux__)
  if (NN <= 1 || p->glm) return;
  const size_t hb = (size_t)p->seq_len * p->head_dim;
  for (int l = 0; l < p->n_attn; l++)
    for (int k = 0; k < NN; k++) {
      int g0, g1;
      node_groups(p->n_kv_heads, k, &g0, &g1);
      size_t idx = (size_t)l * p->n_kv_heads + g0, len = (size_t)(g1 - g0) * hb;
      if (c->kq) {
        bind_range(c->kq + idx * hb, len, NODE_ID[k]);
        bind_range(c->vq + idx * hb, len, NODE_ID[k]);
        bind_range(c->ks + idx * hb / GS, len / GS * sizeof(uint16_t), NODE_ID[k]);
        bind_range(c->vs + idx * hb / GS, len / GS * sizeof(uint16_t), NODE_ID[k]);
      } else if (c->k4q) {
        bind_range(c->k4q + idx * hb / 2, len / 2, NODE_ID[k]);
        bind_range(c->v4q + idx * hb / 2, len / 2, NODE_ID[k]);
        bind_range(c->k4s + idx * hb / 32, len / 32 * sizeof(uint16_t), NODE_ID[k]);
        bind_range(c->k4m + idx * hb / 32, len / 32 * sizeof(uint16_t), NODE_ID[k]);
        bind_range(c->v4s + idx * hb / 32, len / 32 * sizeof(uint16_t), NODE_ID[k]);
        bind_range(c->v4m + idx * hb / 32, len / 32 * sizeof(uint16_t), NODE_ID[k]);
      } else if (c->kf) {
        bind_range(c->kf + idx * hb, len * sizeof(float), NODE_ID[k]);
        bind_range(c->vf + idx * hb, len * sizeof(float), NODE_ID[k]);
      }
    }
#else
  (void)p; (void)c;
#endif
}

static void kv_cache_alloc(const Config* p, int type, KVCache* c) {
  memset(c, 0, sizeof *c);
  c->type = type;
  if (type == KV_I8) {
    size_t nq = (size_t)p->n_attn * p->seq_len * p->kv_dim;
    size_t ns = nq / GS;
    c->kq = calloc(nq, 1);
    c->vq = calloc(nq, 1);
    c->ks = calloc(ns, sizeof(uint16_t));
    c->vs = calloc(ns, sizeof(uint16_t));
    if (!c->kq || !c->vq || !c->ks || !c->vs) {
      fprintf(stderr, "malloc failed (kv i8 cache)!\n");
      exit(EXIT_FAILURE);
    }
  } else if (type == KV_Q4) {
    size_t nq = (size_t)p->n_attn * p->seq_len * p->kv_dim;
    size_t ns = nq / 32;
    c->k4q = calloc(nq / 2, 1);
    c->v4q = calloc(nq / 2, 1);
    c->k4s = calloc(ns, sizeof(uint16_t));
    c->k4m = calloc(ns, sizeof(uint16_t));
    c->v4s = calloc(ns, sizeof(uint16_t));
    c->v4m = calloc(ns, sizeof(uint16_t));
    if (!c->k4q || !c->v4q || !c->k4s || !c->k4m || !c->v4s || !c->v4m) {
      fprintf(stderr, "malloc failed (kv q4 cache)!\n");
      exit(EXIT_FAILURE);
    }
  } else {
    size_t n = (size_t)p->n_attn * p->seq_len * p->kv_dim;
    c->kf = calloc(n, sizeof(float));
    c->vf = p->glm ? calloc(1, sizeof(float)) : calloc(n, sizeof(float));
    if (!c->kf || !c->vf) {
      fprintf(stderr, "malloc failed (kv f32 cache)!\n");
      exit(EXIT_FAILURE);
    }
  }
  kv_cache_bind(p, c);
}

static void kv_cache_free(KVCache* c) {
  free(c->kq); free(c->vq); free(c->ks); free(c->vs);
  free(c->kf); free(c->vf);
  free(c->k4q); free(c->v4q); free(c->k4s); free(c->k4m); free(c->v4s); free(c->v4m);
  memset(c, 0, sizeof *c);
}

// make the model state point at this cache (pointer assignment only)
static void kv_attach(RunState* s, const KVCache* c) {
  s->key_cache = c->kf;
  s->value_cache = c->vf;
  s->key_cache_q = c->kq;
  s->value_cache_q = c->vq;
  s->key_cache_s = c->ks;
  s->value_cache_s = c->vs;
  s->key_cache_q4 = c->k4q;
  s->value_cache_q4 = c->v4q;
  s->key_cache_s4 = c->k4s;
  s->key_cache_m4 = c->k4m;
  s->value_cache_s4 = c->v4s;
  s->value_cache_m4 = c->v4m;
  s->kv_type = c->type;
}

static void kv_detach(RunState* s) {
  s->key_cache = s->value_cache = NULL;
  s->key_cache_q = s->value_cache_q = NULL;
  s->key_cache_s = s->value_cache_s = NULL;
  s->key_cache_q4 = s->value_cache_q4 = NULL;
  s->key_cache_s4 = s->key_cache_m4 = s->value_cache_s4 = s->value_cache_m4 = NULL;
}

static void kv_alloc(RunState* s, const Config* p) {
  s->kv_type = kv_resolve(p);
  kv_cache_alloc(p, s->kv_type, &s->own);
  kv_attach(s, &s->own);
  s->kv_owned = 1;
}

static void kv_free(RunState* s) {
  if (s->kv_owned) {
    kv_cache_free(&s->own);
    s->kv_owned = 0;
  }
  kv_detach(s);
}

static inline size_t kv_row_off(const Config* p, int l, int g, int pos) {  return (size_t)l * p->seq_len * p->kv_dim + (size_t)g * p->seq_len * p->head_dim +
         (size_t)pos * p->head_dim;
}
static inline size_t kv_sc_off(const Config* p, int l, int g, int pos) {
  return kv_row_off(p, l, g, pos) / GS;
}

static inline int8_t* kv_k_i8(RunState* s, const Config* p, int l, int g, int pos) {
  return s->key_cache_q + kv_row_off(p, l, g, pos);
}
static inline int8_t* kv_v_i8(RunState* s, const Config* p, int l, int g, int pos) {
  return s->value_cache_q + kv_row_off(p, l, g, pos);
}
static inline uint16_t* kv_ks(RunState* s, const Config* p, int l, int g, int pos) {
  return s->key_cache_s + kv_sc_off(p, l, g, pos);
}
static inline uint16_t* kv_vs(RunState* s, const Config* p, int l, int g, int pos) {
  return s->value_cache_s + kv_sc_off(p, l, g, pos);
}

static inline size_t kv_row_off_q4(const Config* p, int l, int g, int pos) {
  return kv_row_off(p, l, g, pos) / 2;
}
static inline size_t kv_sc4_off(const Config* p, int l, int g, int pos) {
  return kv_row_off(p, l, g, pos) / 32;
}
static inline int8_t* kv_k4(RunState* s, const Config* p, int l, int g, int pos) {
  return s->key_cache_q4 + kv_row_off_q4(p, l, g, pos);
}
static inline int8_t* kv_v4(RunState* s, const Config* p, int l, int g, int pos) {
  return s->value_cache_q4 + kv_row_off_q4(p, l, g, pos);
}
static inline uint16_t* kv_k4s(RunState* s, const Config* p, int l, int g, int pos) {
  return s->key_cache_s4 + kv_sc4_off(p, l, g, pos);
}
static inline uint16_t* kv_k4m(RunState* s, const Config* p, int l, int g, int pos) {
  return s->key_cache_m4 + kv_sc4_off(p, l, g, pos);
}
static inline uint16_t* kv_v4s(RunState* s, const Config* p, int l, int g, int pos) {
  return s->value_cache_s4 + kv_sc4_off(p, l, g, pos);
}
static inline uint16_t* kv_v4m(RunState* s, const Config* p, int l, int g, int pos) {
  return s->value_cache_m4 + kv_sc4_off(p, l, g, pos);
}

// i8 K/V scales are stored as half precision (fp16 or bf16) to halve scale memory;
// query scales remain float (activations are transient).
static inline uint16_t kv_sc_f2h(float f) {
  if (kv_sc_bf16()) {
    uint32_t u; memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
  }
  half_t h = (half_t)f;
  uint16_t b; memcpy(&b, &h, 2);
  return b;
}
static inline float kv_sc_h2f(uint16_t b) {
  if (kv_sc_bf16()) {
    uint32_t u = (uint32_t)b << 16;
    float f; memcpy(&f, &u, 4);
    return f;
  }
  half_t h; memcpy(&h, &b, 2);
  return (float)h;
}

// quantize one head row (n = head_dim, n % GS == 0)
static inline void kv_store_row(int8_t* dst, uint16_t* sc, const float* src, int n) {
  for (int g = 0; g < n / GS; g++) {
    float s;
    quantize_vec(dst + g * GS, &s, src + g * GS, GS);
    sc[g] = kv_sc_f2h(s);
  }
}

// score = q . k with both sides quantized per GS group
static inline float kv_dot_q8(const int8_t* q, const float* qs, const int8_t* k, const uint16_t* ks, int n) {
  const int ng = n / GS;
  float acc = 0.0f;
  for (int g = 0; g < ng; g++) {
    int32_t iv = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a = vdupq_n_s32(0);
    for (int i = 0; i < GS; i += 16) a = vdotq_s32(a, vld1q_s8(q + g * GS + i), vld1q_s8(k + g * GS + i));
    iv = vaddvq_s32(a);
#else
    for (int i = 0; i < GS; i++) iv += (int32_t)q[g * GS + i] * k[g * GS + i];
#endif
    acc += (float)iv * qs[g] * kv_sc_h2f(ks[g]);
  }
  return acc;
}

// scores of nrows quantized queries [u0, nrows) against one quantized key row (row u written at out[u*stride])
static inline void kv_scores_q8(float* out, int stride, const int8_t* qq, const float* qsc, int u0, int nrows,
                                int hs, int ng, const int8_t* k, const uint16_t* ks, float scale) {
  for (int u = u0; u < nrows; u++) out[(size_t)u * stride] = 0.0f;
  for (int g = 0; g < ng; g++) {
    const int8_t* kg = k + g * GS;
    const float ksg = kv_sc_h2f(ks[g]) * scale;
#if defined(__ARM_FEATURE_DOTPROD)
    if (GS == 64) {
      int8x16_t kv0 = vld1q_s8(kg), kv1 = vld1q_s8(kg + 16), kv2 = vld1q_s8(kg + 32), kv3 = vld1q_s8(kg + 48);
      for (int u = u0; u < nrows; u++) {
        const int8_t* q = qq + (size_t)u * hs + g * 64;
        int32x4_t a = vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), kv0);
        a = vdotq_s32(a, vld1q_s8(q + 16), kv1);
        a = vdotq_s32(a, vld1q_s8(q + 32), kv2);
        a = vdotq_s32(a, vld1q_s8(q + 48), kv3);
        out[(size_t)u * stride] += (float)vaddvq_s32(a) * qsc[(size_t)u * ng + g] * ksg;
      }
      continue;
    }
#endif
    for (int u = u0; u < nrows; u++) {
      const int8_t* q = qq + (size_t)u * hs + g * GS;
      int32_t iv = 0;
#if defined(__ARM_FEATURE_DOTPROD)
      int32x4_t a = vdupq_n_s32(0);
      int i = 0;
      for (; i + 16 <= GS; i += 16) a = vdotq_s32(a, vld1q_s8(q + i), vld1q_s8(kg + i));
      iv = vaddvq_s32(a);
      for (; i < GS; i++) iv += (int32_t)q[i] * kg[i];
#else
      for (int i = 0; i < GS; i++) iv += (int32_t)q[i] * kg[i];
#endif
      out[(size_t)u * stride] += (float)iv * qsc[(size_t)u * ng + g] * ksg;
    }
  }
}

// dequantize one head row into f32 (once per token, then FMA it into every query head of the group)
static inline void kv_dequant_row(float* dst, const int8_t* v, const uint16_t* vs, int n) {
  for (int g = 0; g < n / GS; g++) {
    float f = kv_sc_h2f(vs[g]);
    const int8_t* p = v + g * GS;
    float* d = dst + g * GS;
#if defined(__ARM_NEON)
    if (GS == 64) {
      float32x4_t fv = vdupq_n_f32(f);
      for (int i = 0; i < 64; i += 16) {
        int8x16_t qv = vld1q_s8(p + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(qv)), hi = vmovl_s8(vget_high_s8(qv));
        vst1q_f32(d + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), fv));
        vst1q_f32(d + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), fv));
        vst1q_f32(d + i + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), fv));
        vst1q_f32(d + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), fv));
      }
      continue;
    }
#endif
    for (int i = 0; i < GS; i++) d[i] = f * (float)p[i];
  }
}

// out += a * v, v quantized per GS group (a includes the softmax weight)
static inline void kv_axpy_i8(float* out, float a, const int8_t* v, const uint16_t* vs, int n) {
  const int ng = n / GS;
  for (int g = 0; g < ng; g++) {
    float f = a * kv_sc_h2f(vs[g]);
    float* o = out + g * GS;
    const int8_t* p = v + g * GS;
#if defined(__ARM_NEON)
    float32x4_t fv = vdupq_n_f32(f);
    for (int i = 0; i < GS; i += 16) {
      int8x16_t qv = vld1q_s8(p + i);
      int16x8_t lo = vmovl_s8(vget_low_s8(qv)), hi = vmovl_s8(vget_high_s8(qv));
      vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), fv));
      vst1q_f32(o + i + 4, vfmaq_f32(vld1q_f32(o + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), fv));
      vst1q_f32(o + i + 8, vfmaq_f32(vld1q_f32(o + i + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), fv));
      vst1q_f32(o + i + 12, vfmaq_f32(vld1q_f32(o + i + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), fv));
    }
#else
    for (int i = 0; i < GS; i++) o[i] += f * (float)p[i];
#endif
  }
}

// Q4 KV: each group of 32 values is packed into 16 bytes (byte j = value[j] | value[j+16] << 4)
// with an fp16 scale and min (value = scale * u + min). Queries stay int8 per GS group.
static inline uint16_t kv_f2h(float f) {
  half_t h = (half_t)f;
  uint16_t b;
  memcpy(&b, &h, 2);
  return b;
}
static inline float kv_h2f(uint16_t b) {
  half_t h;
  memcpy(&h, &b, 2);
  return (float)h;
}
static inline void kv_store_row_q4(int8_t* dst, uint16_t* sb, uint16_t* mb, const float* src, int n) {
  for (int g = 0; g < n / 32; g++) {
    const float* x = src + g * 32;
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 32; i++) {
      if (x[i] < mn) mn = x[i];
      if (x[i] > mx) mx = x[i];
    }
    uint16_t sb2 = kv_f2h((mx - mn) / 15.0f), mb2 = kv_f2h(mn);
    sb[g] = sb2;
    mb[g] = mb2;
    float s = kv_h2f(sb2), m = kv_h2f(mb2);
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    uint8_t* d = (uint8_t*)dst + g * 16;
    for (int j = 0; j < 16; j++) {
      int u0 = s > 0.0f ? (int)roundf((x[j] - m) * inv) : 0;
      int u1 = s > 0.0f ? (int)roundf((x[j + 16] - m) * inv) : 0;
      if (u0 < 0) u0 = 0;
      if (u0 > 15) u0 = 15;
      if (u1 < 0) u1 = 0;
      if (u1 > 15) u1 = 15;
      d[j] = (uint8_t)(u0 | (u1 << 4));
    }
  }
}
static inline float kv_dot_q4(const int8_t* q, const float* qs, const int8_t* k4, const uint16_t* ks, const uint16_t* km, int n) {
  const int n32 = n / 32;
  float acc = 0.0f;
  for (int h = 0; h < n32; h++) {
    const uint8_t* p = (const uint8_t*)k4 + h * 16;
    const int8_t* qh = q + h * 32;
    const float qsc = qs[(size_t)h * 32 / GS];
    const float s = kv_h2f(ks[h]), m = kv_h2f(km[h]);
    int32_t dot = 0, qsum = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int8x16_t pv = vld1q_s8((const int8_t*)p);
    int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(pv), vdupq_n_u8(0x0F)));
    int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(pv), 4));
    int8x16_t q0 = vld1q_s8(qh), q1 = vld1q_s8(qh + 16);
    int32x4_t a = vdotq_s32(vdupq_n_s32(0), q0, lo);
    a = vdotq_s32(a, q1, hi);
    dot = vaddvq_s32(a);
    qsum = vaddlvq_s8(q0) + vaddlvq_s8(q1);
#else
    for (int j = 0; j < 16; j++) {
      uint8_t b = p[j];
      dot += (int32_t)qh[j] * (int32_t)(b & 15);
      dot += (int32_t)qh[j + 16] * (int32_t)(b >> 4);
      qsum += (int32_t)qh[j] + (int32_t)qh[j + 16];
    }
#endif
    acc += qsc * (s * (float)dot + m * (float)qsum);
  }
  return acc;
}
static inline void kv_scores_q4(float* out, int stride, const int8_t* qq, const float* qsc, int u0, int nrows,
                                int hs, int ng, const int8_t* k4, const uint16_t* ks, const uint16_t* km, float scale) {
  for (int u = u0; u < nrows; u++) out[(size_t)u * stride] = 0.0f;
  const int n32 = hs / 32;
  for (int h = 0; h < n32; h++) {
    const uint8_t* p = (const uint8_t*)k4 + h * 16;
    const float s = kv_h2f(ks[h]) * scale, m = kv_h2f(km[h]) * scale;
#if defined(__ARM_FEATURE_DOTPROD)
    int8x16_t pv = vld1q_s8((const int8_t*)p);
    int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(pv), vdupq_n_u8(0x0F)));
    int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(pv), 4));
    for (int u = u0; u < nrows; u++) {
      const int8_t* qh = qq + (size_t)u * hs + h * 32;
      int8x16_t q0 = vld1q_s8(qh), q1 = vld1q_s8(qh + 16);
      int32x4_t a = vdotq_s32(vdupq_n_s32(0), q0, lo);
      a = vdotq_s32(a, q1, hi);
      int32_t dot = vaddvq_s32(a);
      int32_t qsum = vaddlvq_s8(q0) + vaddlvq_s8(q1);
      out[(size_t)u * stride] += qsc[(size_t)u * ng + (size_t)h * 32 / GS] * (s * (float)dot + m * (float)qsum);
    }
#else
    for (int u = u0; u < nrows; u++) {
      const int8_t* qh = qq + (size_t)u * hs + h * 32;
      int32_t dot = 0, qsum = 0;
      for (int j = 0; j < 16; j++) {
        uint8_t b = p[j];
        dot += (int32_t)qh[j] * (int32_t)(b & 15);
        dot += (int32_t)qh[j + 16] * (int32_t)(b >> 4);
        qsum += (int32_t)qh[j] + (int32_t)qh[j + 16];
      }
      out[(size_t)u * stride] += qsc[(size_t)u * ng + (size_t)h * 32 / GS] * (s * (float)dot + m * (float)qsum);
    }
#endif
  }
}
static inline void kv_dequant_row_q4(float* dst, const int8_t* v4, const uint16_t* vs, const uint16_t* vm, int n) {
  for (int h = 0; h < n / 32; h++) {
    const uint8_t* p = (const uint8_t*)v4 + h * 16;
    float* d = dst + h * 32;
    const float s = kv_h2f(vs[h]), m = kv_h2f(vm[h]);
#if defined(__ARM_NEON)
    uint8x16_t pv = vld1q_u8(p);
    uint8x16_t lo = vandq_u8(pv, vdupq_n_u8(0x0F));
    uint8x16_t hi = vshrq_n_u8(pv, 4);
    const float32x4_t s4 = vdupq_n_f32(s), m4 = vdupq_n_f32(m);
#define KV_Q4_STORE4(OFF, U32) vst1q_f32(d + (OFF), vfmaq_f32(m4, vcvtq_f32_u32(U32), s4))
    uint16x8_t l16 = vmovl_u8(vget_low_u8(lo)), h16 = vmovl_u8(vget_high_u8(lo));
    KV_Q4_STORE4(0, vmovl_u16(vget_low_u16(l16)));
    KV_Q4_STORE4(4, vmovl_u16(vget_high_u16(l16)));
    KV_Q4_STORE4(8, vmovl_u16(vget_low_u16(h16)));
    KV_Q4_STORE4(12, vmovl_u16(vget_high_u16(h16)));
    l16 = vmovl_u8(vget_low_u8(hi));
    h16 = vmovl_u8(vget_high_u8(hi));
    KV_Q4_STORE4(16, vmovl_u16(vget_low_u16(l16)));
    KV_Q4_STORE4(20, vmovl_u16(vget_high_u16(l16)));
    KV_Q4_STORE4(24, vmovl_u16(vget_low_u16(h16)));
    KV_Q4_STORE4(28, vmovl_u16(vget_high_u16(h16)));
#undef KV_Q4_STORE4
#else
    for (int j = 0; j < 16; j++) {
      uint8_t b = p[j];
      d[j] = s * (float)(b & 15) + m;
      d[j + 16] = s * (float)(b >> 4) + m;
    }
#endif
  }
}
