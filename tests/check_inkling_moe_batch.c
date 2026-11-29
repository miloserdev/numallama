#define TESTING
#include "../src/runq.c"
// check_inkling_moe_batch <model.ink2> <threads>: batched routed MoE vs per-token inkling_moe
int main(int argc, char** argv) {
    int nth = argc > 2 ? atoi(argv[2]) : 8;
    ARCH = ARCH_INKLING; GS = 64; INK_THREADS = nth;
    InklingModel m;
    if (!inkling_load(argv[1], &m)) return 1;
    int fails = 0;
    for (int P = 4; P <= 8; P += 4) {
        float* X = malloc((size_t)P * m.dim * sizeof(float));
        float* y1 = malloc((size_t)P * m.dim * sizeof(float));
        float* y2 = malloc((size_t)P * m.dim * sizeof(float));
        srand(23 + P);
        for (int i = 0; i < P * m.dim; i++) X[i] = ((rand() % 2001) - 1000) / 500.0f;
        for (int i = 0; i < P; i++) inkling_moe(&m, 6, X + (size_t)i * m.dim, y1 + (size_t)i * m.dim);
        inkling_moe_batch(&m, 6, X, P, y2);
        double md = 0; int bad = 0;
        for (int i = 0; i < P * m.dim; i++) {
            double d = fabs((double)y1[i] - y2[i]);
            if (d > md) md = d;
            if (d > 1e-4 * (1.0 + fabs((double)y1[i]))) bad++;
        }
        double t1 = 1e9, t2 = 1e9;
        for (int r = 0; r < 3; r++) {
            double a = ink_now_s();
            for (int i = 0; i < P; i++) inkling_moe(&m, 6, X + (size_t)i * m.dim, y1 + (size_t)i * m.dim);
            double b1 = ink_now_s();
            inkling_moe_batch(&m, 6, X, P, y2);
            double b2 = ink_now_s();
            if (b1 - a < t1) t1 = b1 - a;
            if (b2 - b1 < t2) t2 = b2 - b1;
        }
        printf("P=%d: max|diff| %.6g bad %d  per-token %.1f ms batched %.1f ms (x%.2f)\n",
               P, md, bad, t1 * 1e3, t2 * 1e3, t1 / t2);
        fails += bad != 0;
        free(X); free(y1); free(y2);
    }
    { // coherent prompt: all positions route alike, so each expert sees P tokens
        int P = 8;
        float* X = malloc((size_t)P * m.dim * sizeof(float));
        float* y1 = malloc((size_t)P * m.dim * sizeof(float));
        float* y2 = malloc((size_t)P * m.dim * sizeof(float));
        srand(99);
        for (int i = 0; i < m.dim; i++) X[i] = ((rand() % 2001) - 1000) / 500.0f;
        for (int i = 1; i < P; i++) memcpy(X + (size_t)i * m.dim, X, (size_t)m.dim * sizeof(float));
        double t1 = 1e9, t2 = 1e9;
        for (int r = 0; r < 3; r++) {
            double a = ink_now_s();
            for (int i = 0; i < P; i++) inkling_moe(&m, 6, X + (size_t)i * m.dim, y1 + (size_t)i * m.dim);
            double b1 = ink_now_s();
            inkling_moe_batch(&m, 6, X, P, y2);
            double b2 = ink_now_s();
            if (b1 - a < t1) t1 = b1 - a;
            if (b2 - b1 < t2) t2 = b2 - b1;
        }
        double md = 0;
        for (int i = 0; i < P * m.dim; i++) { double d = fabs((double)y1[i] - y2[i]); if (d > md) md = d; }
        printf("same-X P=8: max|diff| %.6g  per-token %.1f ms batched %.1f ms (x%.2f)\n", md, t1 * 1e3, t2 * 1e3, t1 / t2);
        free(X); free(y1); free(y2);
    }
    ink_cache_free();
    return fails ? 1 : 0;
}
