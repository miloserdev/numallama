#define TESTING
#include "../src/runq.c"
// check_inkling_batch <model.ink2> <threads>: batched Inkling matmul vs per-token decode matmul
static int fails;
static void one(const char* label, QuantizedTensor* w, int n, int rows, int nth) {
    const int ng = n / GS;
    int Bs[] = {3, 8, 16};
    for (int bi = 0; bi < 3; bi++) {
        int B = Bs[bi];
        int8_t* xq = malloc((size_t)B * n);
        float* xs = malloc((size_t)B * ng * sizeof(float));
        float* o1 = malloc((size_t)B * rows * sizeof(float));
        float* o2 = malloc((size_t)B * rows * sizeof(float));
        srand(17 + rows + n + B);
        for (int i = 0; i < B * n; i++) xq[i] = (rand() % 255) - 127;
        for (int i = 0; i < B * ng; i++) xs[i] = 0.001f + (rand() % 1000) * 1e-6f;
        for (int b = 0; b < B; b++) ink_mm(o1 + (size_t)b * rows, xq + (size_t)b * n, xs + (size_t)b * ng, w, n, 0, rows);
        ink_mm_batch(o2, rows, xq, xs, B, w, n, 0, rows);
        double md = 0; int bad = 0;
        for (int b = 0; b < B; b++)
            for (int i = 0; i < rows; i++) {
                double d = fabs((double)o1[(size_t)b * rows + i] - o2[(size_t)b * rows + i]);
                if (d > md) md = d;
                if (d > 1e-3 * (1.0 + fabs((double)o1[(size_t)b * rows + i]))) bad++;
            }
        printf("%-18s bits %d B %2d n %4d rows %4d T%2d: max|diff| %.6g bad %d", label, w->bits, B, n, rows, nth, md, bad);
        if (B == 16) { // payoff of weight reuse: 16 decode calls vs one batched call
            double t1 = 1e9, t2 = 1e9;
            for (int r = 0; r < 3; r++) {
                double a = ink_now_s();
                for (int b = 0; b < B; b++) ink_mm(o1 + (size_t)b * rows, xq + (size_t)b * n, xs + (size_t)b * ng, w, n, 0, rows);
                double b1 = ink_now_s();
                ink_mm_batch(o2, rows, xq, xs, B, w, n, 0, rows);
                double b2 = ink_now_s();
                if (b1 - a < t1) t1 = b1 - a;
                if (b2 - b1 < t2) t2 = b2 - b1;
            }
            printf("  per-token %.2f ms batched %.2f ms (x%.2f)", t1 * 1e3, t2 * 1e3, t1 / t2);
        }
        printf("\n");
        fails += bad != 0;
        free(xq); free(xs); free(o1); free(o2);
    }
}
int main(int argc, char** argv) {
    int nth = argc > 2 ? atoi(argv[2]) : 8;
    ARCH = ARCH_INKLING; GS = 64; INK_THREADS = nth;
    InklingModel m;
    if (!inkling_load(argv[1], &m)) return 1;
    one("attn.wq", ink_pack_cached(&m, 6, "attn.wq_du.weight"), m.dim, m.heads * m.head_dim, nth);
    one("router", ink_pack_cached(&m, 6, "mlp.gate.weight"), m.dim, m.experts, nth);
    one("expert.w13", ink_pack_expert_cached(&m, 6, "w13", 0), m.dim, 2 * m.inter, nth);
    one("expert.w2", ink_pack_expert_cached(&m, 6, "w2", 0), m.inter, m.dim, nth);
    ink_cache_free();
    return fails ? 1 : 0;
}
