// ----------------------------------------------------------------------------
// Optional LoRA adapters (runtime low-rank deltas on Q8/Q4 linear layers).
// Adapter file layout (little endian):
//   char magic[8] = "NULORA01"; u32 version=1; u32 n_layers;
//   per layer: u32 name_len; char target[name_len];
//              u32 out_dim, in_dim, rank; f32 scale;
//              f32 A[rank * in_dim]; f32 B[out_dim * rank];
// Target names: q/k/v/o/gate.<idx>, win/wout.<idx>, w1/w2/w3.<idx>.
// Pool: RUNQ_LORA_DIR directory + RUNQ_LORA name/path (active adapter), LRU eviction.
#include <pthread.h>

#define LORA_MAGIC "NULORA01"
#define LORA_VER 1u
#define LORA_POOL_MAX 8

typedef struct LoRALayer {
    char target[64];
    const QuantizedTensor *w;
    int out_dim, in_dim, rank;
    float scale;
    float *A, *B; // A: (rank, in_dim), B: (out_dim, rank)
    pthread_mutex_t mu;
    int mu_ok;
    int cache_valid;
    uint64_t cache_gen;
    const void *cache_xq, *cache_xs;
    int cache_B, cache_n, zcap;
    float *z; // (B, rank)
} LoRALayer;

typedef struct LoRAAdapter {
    int nl;
    LoRALayer *L;
    LoRALayer **map;
    size_t mcap;
} LoRAAdapter;

typedef struct { char name[128]; LoRAAdapter *a; long last_use; } LoRAPoolEntry;
static LoRAPoolEntry g_lora_pool[LORA_POOL_MAX];
static LoRAAdapter *g_lora_active = NULL;
static uint64_t g_lora_gen = 0;
static Transformer *g_lora_model = NULL;

static inline void lora_step(void) {
    if (g_lora_active) g_lora_gen++;
}
static LoRAAdapter *lora_active_ptr(void) { return g_lora_active; }
static void lora_set_active_ptr(LoRAAdapter *a) { g_lora_active = a; g_lora_gen++; }

static void lora_free_adapter(LoRAAdapter *a) {
    if (!a) return;
    for (int i = 0; i < a->nl; i++) {
        LoRALayer *L = &a->L[i];
        if (L->mu_ok) pthread_mutex_destroy(&L->mu);
        free(L->A); free(L->B); free(L->z);
    }
    free(a->L); free(a->map); free(a);
}

static LoRALayer *lora_map_find(const LoRAAdapter *a, const QuantizedTensor *w) {
    if (!a || !a->map || !a->mcap) return NULL;
    size_t i = (((uintptr_t)w >> 4) * 11400714819323198485ULL) & (a->mcap - 1);
    for (size_t k = 0; k < a->mcap; k++) {
        LoRALayer *L = a->map[i];
        if (!L) return NULL;
        if (L->w == w) return L;
        i = (i + 1) & (a->mcap - 1);
    }
    return NULL;
}

static int lora_parse_idx(const char *s, int *idx) {
    if (!s || !*s) return 0;
    char *e = NULL;
    long v = strtol(s, &e, 10);
    if (!e || *e || v < 0 || v > 100000) return 0;
    *idx = (int)v;
    return 1;
}

static const QuantizedTensor *lora_resolve(const Config *p, const TransformerWeights *tw, const char *target, int *od, int *id) {
    const char *dot = strchr(target, '.');
    if (!dot || dot == target) return NULL;
    char nm[32];
    size_t n = (size_t)(dot - target);
    if (n >= sizeof nm) return NULL;
    memcpy(nm, target, n); nm[n] = '\0';
    int idx = -1;
    if (!lora_parse_idx(dot + 1, &idx)) return NULL;
    if (p->n_experts > 0 && (!strcmp(nm, "w1") || !strcmp(nm, "w2") || !strcmp(nm, "w3"))) return NULL;
    if (!strcmp(nm, "q") || !strcmp(nm, "k") || !strcmp(nm, "v") || !strcmp(nm, "o") || !strcmp(nm, "gate")) {
        if (idx >= p->n_attn) return NULL;
        if (!strcmp(nm, "q")) { *od = p->q_dim; *id = p->dim; return tw->wq + idx; }
        if (!strcmp(nm, "k")) { *od = p->kv_dim; *id = p->dim; return tw->wk + idx; }
        if (!strcmp(nm, "v")) { *od = p->kv_dim; *id = p->dim; return tw->wv + idx; }
        if (!strcmp(nm, "o")) { *od = p->dim; *id = p->q_dim; return tw->wo + idx; }
        if (!tw->wgate) return NULL;
        *od = p->q_dim; *id = p->dim; return tw->wgate + idx;
    }
    if (!strcmp(nm, "win") || !strcmp(nm, "wout")) {
        int nlin = p->n_layers - p->n_attn;
        if (!p->hybrid || idx >= nlin || !tw->w_in || !tw->w_out) return NULL;
        if (!strcmp(nm, "win")) { *od = p->lin_in; *id = p->dim; return tw->w_in + idx; }
        *od = p->dim; *id = p->lin_nv * p->lin_dv; return tw->w_out + idx;
    }
    if (!strcmp(nm, "w1") || !strcmp(nm, "w3")) {
        if (idx >= p->n_layers) return NULL;
        *od = p->hidden_dim; *id = p->dim;
        return (!strcmp(nm, "w1") ? tw->w1 : tw->w3) + idx;
    }
    if (!strcmp(nm, "w2")) {
        if (idx >= p->n_layers) return NULL;
        *od = p->dim; *id = p->hidden_dim; return tw->w2 + idx;
    }
    return NULL;
}

static void lora_bind_adapter(Transformer *tr, LoRAAdapter *a) {
    const Config *p = &tr->config;
    const TransformerWeights *tw = &tr->weights;
    free(a->map); a->map = NULL; a->mcap = 0;
    size_t cap = 8;
    while (cap < (size_t)a->nl * 2 + 2) cap <<= 1;
    a->map = calloc(cap, sizeof(LoRALayer*));
    if (!a->map) return;
    a->mcap = cap;
    for (int i = 0; i < a->nl; i++) {
        LoRALayer *L = &a->L[i];
        L->w = NULL;
        int od = 0, id = 0;
        const QuantizedTensor *w = lora_resolve(p, tw, L->target, &od, &id);
        if (!w || od != L->out_dim || id != L->in_dim) {
            fprintf(stderr, "[lora] target %s skipped (model dims mismatch or unsupported)\n", L->target);
            continue;
        }
        L->w = w;
        size_t j = (((uintptr_t)w >> 4) * 11400714819323198485ULL) & (a->mcap - 1);
        while (a->map[j]) j = (j + 1) & (a->mcap - 1);
        a->map[j] = L;
    }
}

static LoRAAdapter *lora_load_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[8];
    uint32_t ver = 0, nl = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, LORA_MAGIC, 8) || fread(&ver, 4, 1, f) != 1 ||
        fread(&nl, 4, 1, f) != 1 || ver != LORA_VER || nl == 0 || nl > 2048) {
        fclose(f); return NULL;
    }
    LoRAAdapter *a = calloc(1, sizeof *a);
    if (!a) { fclose(f); return NULL; }
    a->nl = (int)nl;
    a->L = calloc(nl, sizeof(LoRALayer));
    if (!a->L) { free(a); fclose(f); return NULL; }
    int ok = 1;
    for (uint32_t i = 0; i < nl && ok; i++) {
        LoRALayer *L = &a->L[i];
        uint32_t nlen = 0;
        if (fread(&nlen, 4, 1, f) != 1 || nlen == 0 || nlen >= sizeof L->target) { ok = 0; break; }
        if (fread(L->target, 1, nlen, f) != nlen) { ok = 0; break; }
        L->target[nlen] = '\0';
        uint32_t od = 0, id = 0, rk = 0;
        if (fread(&od, 4, 1, f) != 1 || fread(&id, 4, 1, f) != 1 || fread(&rk, 4, 1, f) != 1 ||
            fread(&L->scale, 4, 1, f) != 1 || !od || !id || !rk) { ok = 0; break; }
        L->out_dim = (int)od; L->in_dim = (int)id; L->rank = (int)rk;
        pthread_mutex_init(&L->mu, NULL);
        L->mu_ok = 1;
        size_t na = (size_t)rk * id, nb = (size_t)od * rk;
        L->A = malloc(na * sizeof(float));
        L->B = malloc(nb * sizeof(float));
        if (!L->A || !L->B || fread(L->A, sizeof(float), na, f) != na || fread(L->B, sizeof(float), nb, f) != nb) { ok = 0; break; }
    }
    fclose(f);
    if (!ok) { lora_free_adapter(a); return NULL; }
    return a;
}

static void lora_pool_trim(void) {
    for (;;) {
        int used = 0, freei = -1;
        for (int i = 0; i < LORA_POOL_MAX; i++) {
            if (g_lora_pool[i].a) { used++; }
            else if (freei < 0) freei = i;
        }
        if (used < LORA_POOL_MAX) return;
        int old = -1;
        for (int i = 0; i < LORA_POOL_MAX; i++)
            if (g_lora_pool[i].a && g_lora_pool[i].a != g_lora_active &&
                (old < 0 || g_lora_pool[i].last_use < g_lora_pool[old].last_use)) old = i;
        if (old < 0) return;
        lora_free_adapter(g_lora_pool[old].a);
        g_lora_pool[old].a = NULL;
        g_lora_pool[old].name[0] = '\0';
    }
}

static int lora_select(const char *name_or_path) {
    if (!name_or_path || !name_or_path[0]) {
        g_lora_active = NULL;
        g_lora_gen++;
        return 1;
    }
    char path[1024];
    const char *dir = getenv("RUNQ_LORA_DIR");
    if (dir && dir[0] && !strchr(name_or_path, '/')) {
        snprintf(path, sizeof path, "%s/%s", dir, name_or_path);
        FILE *t = fopen(path, "rb");
        if (t) fclose(t);
        else {
            snprintf(path, sizeof path, "%s/%s.lora", dir, name_or_path);
            t = fopen(path, "rb");
            if (t) fclose(t);
            else snprintf(path, sizeof path, "%s", name_or_path);
        }
    } else snprintf(path, sizeof path, "%s", name_or_path);
    for (int i = 0; i < LORA_POOL_MAX; i++) {
        if (g_lora_pool[i].a && (!strcmp(g_lora_pool[i].name, name_or_path) || !strcmp(g_lora_pool[i].name, path))) {
            g_lora_pool[i].last_use = time(NULL);
            g_lora_active = g_lora_pool[i].a;
            g_lora_gen++;
            return 1;
        }
    }
    lora_pool_trim();
    int slot = -1;
    for (int i = 0; i < LORA_POOL_MAX; i++) if (!g_lora_pool[i].a) { slot = i; break; }
    if (slot < 0) return 0;
    LoRAAdapter *a = lora_load_file(path);
    if (!a) { fprintf(stderr, "[lora] cannot load adapter: %s\n", path); return 0; }
    if (g_lora_model) lora_bind_adapter(g_lora_model, a);
    g_lora_pool[slot].a = a;
    snprintf(g_lora_pool[slot].name, sizeof g_lora_pool[slot].name, "%s", name_or_path);
    g_lora_pool[slot].last_use = time(NULL);
    g_lora_active = a;
    g_lora_gen++;
    return 1;
}

static void lora_model_init(Transformer *tr) {
    g_lora_model = tr;
    for (int i = 0; i < LORA_POOL_MAX; i++)
        if (g_lora_pool[i].a) lora_bind_adapter(tr, g_lora_pool[i].a);
    const char *e = getenv("RUNQ_LORA");
    if (e && e[0] && !g_lora_active) lora_select(e);
}

static void lora_ensure_z(LoRALayer *L, const int8_t *xq, const float *xs, int B, int n) {
    pthread_mutex_lock(&L->mu);
    if (L->cache_valid && L->cache_gen == g_lora_gen && L->cache_xq == xq && L->cache_xs == xs &&
        L->cache_B == B && L->cache_n == n) {
        pthread_mutex_unlock(&L->mu);
        return;
    }
    size_t need = (size_t)B * L->rank;
    if ((int)need > L->zcap) {
        float *nz = realloc(L->z, need * sizeof(float));
        if (!nz) { pthread_mutex_unlock(&L->mu); return; }
        L->z = nz; L->zcap = (int)need;
    }
    const float *A = L->A;
    int rank = L->rank, in = L->in_dim;
    int ng = n / GS;
    for (int b = 0; b < B; b++) {
        const int8_t *xq_b = xq + (size_t)b * n;
        const float *xs_b = xs + (size_t)b * ng;
        float *z = L->z + (size_t)b * rank;
        for (int r = 0; r < rank; r++) {
            const float *ar = A + (size_t)r * in;
            float acc = 0.0f;
            for (int k = 0; k < n; k++) acc += (float)xq_b[k] * xs_b[k / GS] * ar[k];
            z[r] = acc;
        }
    }
    L->cache_valid = 1; L->cache_gen = g_lora_gen; L->cache_xq = xq; L->cache_xs = xs;
    L->cache_B = B; L->cache_n = n;
    pthread_mutex_unlock(&L->mu);
}

static void lora_apply_rows(float *out, const int8_t *xq, const float *xs, const QuantizedTensor *w, int n, int r0, int r1) {
    if (!g_lora_active) return;
    LoRALayer *L = lora_map_find(g_lora_active, w);
    if (!L) return;
    lora_ensure_z(L, xq, xs, 1, n);
    float *z = L->z;
    if (!z) return;
    const int rank = L->rank;
    const float *B = L->B;
    const float scale = L->scale;
    for (int i = r0; i < r1; i++) {
        const float *bi = B + (size_t)i * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; r++) acc += bi[r] * z[r];
        out[i] += scale * acc;
    }
}

static void lora_apply_batch(float *out, int ldo, const int8_t *xq, const float *xs, int Bn,
                             const QuantizedTensor *w, int n, int r0, int r1) {
    if (!g_lora_active || Bn <= 0) return;
    LoRALayer *L = lora_map_find(g_lora_active, w);
    if (!L) return;
    lora_ensure_z(L, xq, xs, Bn, n);
    float *z = L->z;
    if (!z) return;
    const int rank = L->rank;
    const float *Bm = L->B;
    const float scale = L->scale;
    for (int b = 0; b < Bn; b++) {
        float *o = out + (size_t)b * ldo;
        const float *zb = z + (size_t)b * rank;
        for (int i = r0; i < r1; i++) {
            const float *bi = Bm + (size_t)i * rank;
            float acc = 0.0f;
            for (int r = 0; r < rank; r++) acc += bi[r] * zb[r];
            o[i] += scale * acc;
        }
    }
}
