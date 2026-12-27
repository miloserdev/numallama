#include <stddef.h>
#define TESTING
#include "../src/runq.c"
static double maxdiff(float *a, float *b, int n, int *am, int *bm) {
    double d = 0; *am = *bm = 0;
    for (int i = 0; i < n; i++) {
        double e = fabs((double)a[i] - b[i]);
        if (e > d) d = e;
        if (a[i] > a[*am]) *am = i;
        if (b[i] > b[*bm]) *bm = i;
    }
    return d;
}
static int gV = 0;
static float *run(char *model, char *mmapv) {
    if (mmapv) setenv("RUNQ_MMAP", mmapv, 1); else unsetenv("RUNQ_MMAP");
    Transformer t; build_transformer(&t, model, 256);
    init_pool(&t, 1);
    int toks[4] = {1000, 1001, 1002, 1003};
    float *l = forward_batch(&t, toks, 4, 0, NULL);
    int V = t.config.vocab_size;
    gV = V;
    float *out = malloc((size_t)V * sizeof(float));
    memcpy(out, l, (size_t)V * sizeof(float));
    free_pool(); P_cur = NULL; free_transformer(&t);
    return out;
}
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model\n", argv[0]); return 2; }
    char cache[512]; snprintf(cache, sizeof cache, "/tmp/check_packed_%d.packed", (int)getpid());
    unlink(cache);
    setenv("RUNQ_PACK_CACHE", cache, 1);
    unsetenv("RUNQ_MMAP");
    float *fresh = run(argv[1], NULL);
    int V = gV;
    struct stat st;
    if (stat(cache, &st) != 0 || st.st_size <= (off_t)sizeof(PackMeta)) { fprintf(stderr, "cache not written\n"); return 1; }
    float *cached = run(argv[1], NULL);
    int am, bm; double md = maxdiff(fresh, cached, V, &am, &bm);
    printf("packed cache: max|diff| %.6f argmax %d vs %d\n", md, am, bm);
    int fail = md > 1e-4 || am != bm;
    FILE *f = fopen(cache, "r+b"); // corrupt version -> must be rejected and rebuilt
    if (f) { uint32_t bad = PACK_CACHE_VER + 1; fseek(f, offsetof(PackMeta, ver), SEEK_SET); fwrite(&bad, 4, 1, f); fclose(f); }
    float *rebuilt = run(argv[1], NULL);
    md = maxdiff(fresh, rebuilt, V, &am, &bm);
    printf("rebuilt after corrupt header: max|diff| %.6f argmax %d vs %d\n", md, am, bm);
    if (md > 1e-4 || am != bm) fail = 1;
    unsetenv("RUNQ_PACK_CACHE");
    float *mapped = run(argv[1], "1");
    md = maxdiff(fresh, mapped, V, &am, &bm);
    printf("mmap private: max|diff| %.6f argmax %d vs %d\n", md, am, bm);
    if (md > 1e-4 || am != bm) fail = 1;
    free(fresh); free(cached); free(rebuilt); free(mapped); unlink(cache);
    printf("%s\n", fail ? "FAIL" : "OK");
    return fail;
}
