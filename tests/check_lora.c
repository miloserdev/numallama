#define TESTING
#include "../src/runq.c"
static void put32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void write_adapter(const char *path, const char *target, int out, int in, int rank, float scale, float seed) {
    FILE *f = fopen(path, "wb");
    fwrite("NULORA01", 1, 8, f);
    put32(f, 1); put32(f, 1);
    uint32_t nl = (uint32_t)strlen(target);
    put32(f, nl); fwrite(target, 1, nl, f);
    put32(f, (uint32_t)out); put32(f, (uint32_t)in); put32(f, (uint32_t)rank);
    fwrite(&scale, 4, 1, f);
    for (size_t i = 0; i < (size_t)rank * in; i++) { float v = seed * (float)((int)(i % 7) - 3) * 0.01f; fwrite(&v, 4, 1, f); }
    for (size_t i = 0; i < (size_t)out * rank; i++) { float v = (float)((int)((i * 3) % 5) - 2) * 0.02f; fwrite(&v, 4, 1, f); }
    fclose(f);
}
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model\n", argv[0]); return 2; }
    unsetenv("RUNQ_LORA"); unsetenv("RUNQ_LORA_DIR");
    Transformer t;
    build_transformer(&t, argv[1], 512);
    Config *p = &t.config;
    const int dim = p->dim, qdim = p->hidden_dim;
    char path[512];
    snprintf(path, sizeof path, "/tmp/check_lora_%d.lora", (int)getpid());
    write_adapter(path, "w1.0", qdim, dim, 4, 10.0f, 1.7f);
    setenv("RUNQ_LORA", path, 1);
    lora_model_init(&t);
    if (!g_lora_active) { fprintf(stderr, "adapter failed to load\n"); return 1; }

    static int8_t xq[4096];
    float xs[4096 / 64];
    float x[4096];
    GS = 64;
    for (int i = 0; i < dim; i++) x[i] = (float)((i * 7) % 13 - 6) * 0.1f;
    quantize_vec(xq, xs, x, dim);
    float *out0 = calloc((size_t)qdim, sizeof(float));
    float *out1 = calloc((size_t)qdim, sizeof(float));
    lora_select(NULL);
    matmul_rows(out0, xq, xs, t.weights.w1, dim, 0, qdim);
    lora_select(path);
    lora_step();
    matmul_rows(out1, xq, xs, t.weights.w1, dim, 0, qdim);
    LoRALayer *L = lora_map_find(g_lora_active, t.weights.w1);
    if (!L) { fprintf(stderr, "target q.0 not bound\n"); return 1; }
    double md = 0, mref = 0;
    for (int i = 0; i < qdim; i++) {
        double acc = 0;
        for (int r = 0; r < L->rank; r++) {
            double z = 0;
            for (int k = 0; k < dim; k++) z += (double)xq[k] * xs[k / 64] * L->A[(size_t)r * dim + k];
            acc += L->B[(size_t)i * L->rank + r] * z;
        }
        double ref = L->scale * acc;
        double got = out1[i] - out0[i];
        double e = fabs(got - ref);
        if (e > md) md = e;
        if (fabs(ref) > mref) mref = fabs(ref);
    }
    printf("single matmul LoRA: max|diff| %.6f (max |delta| %.4f)\n", md, mref);
    int fail = md > 1e-3 || mref < 1e-4;

    // batched application (B=2 identical rows) must add the same delta per row
    float *ob0 = calloc((size_t)qdim * 2, sizeof(float));
    float *ob1 = calloc((size_t)qdim * 2, sizeof(float));
    static int8_t xbq[8192];
    float xbs[8192 / 64];
    memcpy(xbq, xq, dim); memcpy(xbq + dim, xq, dim);
    memcpy(xbs, xs, sizeof(xs)); memcpy(xbs + dim / 64, xs, sizeof(xs));
    lora_select(NULL);
    matmul_rows_batch(ob0, qdim, xbq, xbs, 2, t.weights.w1, dim, 0, qdim);
    lora_select(path);
    lora_step();
    matmul_rows_batch(ob1, qdim, xbq, xbs, 2, t.weights.w1, dim, 0, qdim);
    double bmd = 0;
    for (int i = 0; i < qdim * 2; i++) { double e = fabs((ob1[i] - ob0[i]) - (out1[i % qdim] - out0[i % qdim])); if (e > bmd) bmd = e; }
    printf("batch matmul LoRA: max|diff| %.6f\n", bmd);
    if (bmd > 1e-3) fail = 1;

    // pool + LRU and end-to-end forward
    init_pool(&t, 1);
    lora_select(path);
    forward(&t, 42, 0);
    float *l1 = forward(&t, 43, 1);
    int V = p->vocab_size;
    float *lcopy = malloc((size_t)V * sizeof(float));
    memcpy(lcopy, l1, (size_t)V * sizeof(float));
    lora_select(NULL);
    forward(&t, 42, 0);
    float *l0 = forward(&t, 43, 1);
    double ld = 0;
    for (int i = 0; i < V; i++) { double e = fabs(lcopy[i] - l0[i]); if (e > ld) ld = e; }
    printf("forward logits delta: max|diff| %.9e (l0[0]=%.6f)\n", ld, l0[0]);
    free(lcopy);
    if (ld < 1e-6) fail = 1;
    // pool: two named adapters in RUNQ_LORA_DIR, LRU selection
    char dir[256];
    snprintf(dir, sizeof dir, "/tmp/check_lora_dir_%d", (int)getpid());
    mkdir(dir, 0755);
    char pa[512], pb[512];
    snprintf(pa, sizeof pa, "%s/a", dir); snprintf(pb, sizeof pb, "%s/b", dir);
    write_adapter(pa, "w1.0", qdim, dim, 4, 10.0f, 1.7f);
    write_adapter(pb, "w2.0", dim, qdim, 4, 10.0f, 1.7f);
    setenv("RUNQ_LORA_DIR", dir, 1);
    if (!lora_select("a")) fail = 1;
    if (!lora_select("b")) fail = 1;
    if (!lora_select("a")) fail = 1;
    printf("adapter pool: %s\n", fail ? "FAIL" : "OK");
    unlink(pa); unlink(pb); rmdir(dir);
    free_pool(); free_transformer(&t);
    free(out0); free(out1); free(ob0); free(ob1); unlink(path);
    printf("%s\n", fail ? "FAIL" : "OK");
    return fail;
}
