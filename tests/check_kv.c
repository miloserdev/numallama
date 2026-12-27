#define TESTING
#include "../src/runq.c"
// int8 KV helpers against a float reference: quantization error must stay tiny, and the axpy must
// match a float accumulation of the dequantized values.
static float frand(void) { return (float)rand() / (float)RAND_MAX * 2.0f - 1.0f; }
int main(void) {
    GS = 64;
    int n = 256;
    static int8_t qi[256], ki[256], vi[256];
    static float qs[4], qf[256], kf[256], vf[256];
    static uint16_t ks[4], vs[4];
    srand(42);
    for (int i = 0; i < n; i++) { qf[i] = frand(); kf[i] = frand() * 3.0f; vf[i] = frand(); }
    quantize_vec(qi, qs, qf, n);
    kv_store_row(ki, ks, kf, n);
    kv_store_row(vi, vs, vf, n);

    double ref = 0, err = 0;
    for (int i = 0; i < n; i++) ref += qf[i] * kf[i];
    float got = kv_dot_q8(qi, qs, ki, ks, n);
    err = fabs(got - ref) / (fabs(ref) + 1e-6);
    printf("dot: ref %.6f got %.6f rel.err %.4f%%\n", ref, got, err * 100);

    static float o1[256], o2[256];
    memset(o1, 0, sizeof o1);
    memset(o2, 0, sizeof o2);
    float a = 0.37f;
    kv_axpy_i8(o1, a, vi, vs, n);
    for (int i = 0; i < n; i++) o2[i] += a * vf[i];
    double me = 0, mr = 0;
    for (int i = 0; i < n; i++) { double d = fabs(o1[i] - o2[i]); if (d > me) me = d; if (fabs(o2[i]) > mr) mr = fabs(o2[i]); }
    printf("axpy: max abs err %.6f (max |ref| %.4f)\n", me, mr);

    // Q4 codec: dequant error and dot against the dequantized reference
    static int8_t k4[128];
    static uint16_t k4s[8], k4m[8];
    static float kdq[256];
    kv_store_row_q4(k4, k4s, k4m, kf, n);
    kv_dequant_row_q4(kdq, k4, k4s, k4m, n);
    double q4e = 0;
    for (int i = 0; i < n; i++) { double d = fabs(kdq[i] - kf[i]); if (d > q4e) q4e = d; }
    double ref4 = 0;
    for (int i = 0; i < n; i++) ref4 += (qi[i] * qs[i / GS]) * kdq[i];
    float got4 = kv_dot_q4(qi, qs, k4, k4s, k4m, n);
    double err4 = fabs(got4 - ref4) / (fabs(ref4) + 1e-6);
    printf("q4: max dequant err %.5f, dot ref %.6f got %.6f rel.err %.4f%%\n", q4e, ref4, got4, err4 * 100);
    int ok = err < 0.05 && me < 0.02 && err4 < 1e-4 && q4e < 0.5;
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
