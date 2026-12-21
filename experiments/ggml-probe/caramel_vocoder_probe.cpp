// Feasibility probe: the Caramel-2 vocoder op chain implemented in ggml.
// Verifies conv1d (causal), snake activation and conv_transpose1d upsampling
// against a naive reference in plain C++.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

static float snakef(float x, float a) {
    float s = sinf(a * x);
    return x + s * s / (a + 1e-9f);
}

static void ref_conv1d(const std::vector<float>& in, int cin, int T,
                       const std::vector<float>& wt, const std::vector<float>& bias,
                       int cout, int K, std::vector<float>& out) {
    out.assign(cout * T, 0.0f);
    for (int co = 0; co < cout; co++)
        for (int t = 0; t < T; t++) {
            float acc = bias[co];
            for (int ci = 0; ci < cin; ci++)
                for (int k = 0; k < K; k++) {
                    int ts = t - k;
                    if (ts >= 0) acc += in[ci * T + ts] * wt[(co * cin + ci) * K + k];
                }
            out[co * T + t] = acc;
        }
}

static void ref_conv_transpose1d(const std::vector<float>& in, int cin, int T,
                                 const std::vector<float>& wt, int cout, int K, int S,
                                 std::vector<float>& out) {
    int Tout = T * S + (K - S);
    out.assign(cout * Tout, 0.0f);
    for (int t = 0; t < T; t++)
        for (int ci = 0; ci < cin; ci++)
            for (int co = 0; co < cout; co++)
                for (int k = 0; k < K; k++) {
                    int pos = t * S + k;
                    if (pos < Tout)
                        out[co * Tout + pos] += in[ci * T + t] * wt[(ci * cout + co) * K + k];
                }
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    const int CIN = 8, COUT = 8, K = 7, T = 40, STRIDE = 4, KT = 8;

    std::vector<float> input(CIN * T), wt(COUT * CIN * K), bias(COUT), wtt(CIN * COUT * KT);
    for (auto& v : input) v = nd(rng);
    for (auto& v : wt)    v = nd(rng) * 0.5f;
    for (auto& v : wtt)   v = nd(rng) * 0.5f;
    for (auto& v : bias)  v = nd(rng) * 0.1f;
    const float a_snake = 3.0f;

    struct ggml_init_params params = { 64u * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx = ggml_init(params);
    struct ggml_cgraph* gf = ggml_new_graph(ctx);

    // in-tree pattern: x as [CIN, T] matrix (ne0=CIN? no: ggml stores [ne0, ne1]; we use [C, T] then transpose)
    struct ggml_tensor* xc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, CIN, T); // [Cin, T] logically, stored transposed
    struct ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, CIN, COUT);
    struct ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, COUT);

    // transpose to [T, Cin], causal left pad K-1, conv pad 0, result [T, Cout]
    struct ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, xc));
    xt = ggml_pad_ext(ctx, xt, K - 1, 0, 0, 0, 0, 0, 0, 0);
    struct ggml_tensor* h = ggml_conv_1d(ctx, w, xt, 1, 0, 1);
    h = ggml_add(ctx, h, ggml_reshape_3d(ctx, b, 1, COUT, 1));

    {
        struct ggml_tensor* ax = ggml_scale(ctx, h, a_snake);
        struct ggml_tensor* s  = ggml_sin(ctx, ax);
        s = ggml_sqr(ctx, s);
        s = ggml_scale(ctx, s, 1.0f / a_snake);
        h = ggml_add(ctx, h, s);
    }

    struct ggml_tensor* wtup = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, KT, COUT, CIN);
    struct ggml_tensor* hm = ggml_cont(ctx, ggml_reshape_2d(ctx, h, h->ne[0], h->ne[1]));
    struct ggml_tensor* y = ggml_conv_transpose_1d(ctx, wtup, hm, STRIDE, 0, 1);
    ggml_build_forward_expand(gf, y);

    struct ggml_backend* backend = ggml_backend_cpu_init();
    ggml_backend_alloc_ctx_tensors(ctx, backend);

    // x: ggml layout [T, Cin] - element (t, c) at index c*T + t
    {
        // xc stored as [ne0=Cin, ne1=T]: element (c, t) at t*Cin + c
        std::vector<float> tmp(T * CIN, 0.0f);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < CIN; c++)
                tmp[t * CIN + c] = input[c * T + t];
        ggml_backend_tensor_set(xc, tmp.data(), 0, tmp.size() * sizeof(float));
    }
    // w: ggml conv weight layout [K, Cin, Cout] - element (k, ci, co) at (co*Cin + ci)*K + k
    {
        std::vector<float> tmp(K * CIN * COUT);
        for (int k = 0; k < K; k++)
            for (int ci = 0; ci < CIN; ci++)
                for (int co = 0; co < COUT; co++)
                    tmp[(co * CIN + ci) * K + k] = wt[(co * CIN + ci) * K + (K - 1 - k)]; // try flipped kernel
        ggml_backend_tensor_set(w, tmp.data(), 0, tmp.size() * sizeof(float));
        ggml_backend_tensor_set(b, bias.data(), 0, bias.size() * sizeof(float));
    }
    // wtup: ggml conv_transpose weight layout [KT, Cout, Cin] - element (k, co, ci) at (ci*Cout + co)*KT + k
    {
        std::vector<float> tmp(KT * COUT * CIN);
        for (int k = 0; k < KT; k++)
            for (int co = 0; co < COUT; co++)
                for (int ci = 0; ci < CIN; ci++)
                    tmp[(ci * COUT + co) * KT + k] = wtt[(ci * COUT + co) * KT + k];
        ggml_backend_tensor_set(wtup, tmp.data(), 0, tmp.size() * sizeof(float));
    }

    ggml_build_forward_expand(gf, h);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> hout(ggml_nelements(h));
    ggml_backend_tensor_get(h, hout.data(), 0, hout.size() * sizeof(float));
    // reference conv+snake on the fly for early comparison
    std::vector<float> refc0;
    ref_conv1d(input, CIN, T, wt, bias, COUT, K, refc0);
    for (auto& v : refc0) v = snakef(v, a_snake);
    double d0 = 0.0;
    for (int co = 0; co < COUT; co++)
        for (int t = 0; t < T; t++) {
            // h layout: [T, Cout] -> element (t, co) at co*T + t (col-major ne0=T)
            float gv = hout[co * T + t];
            float rv = refc0[co * T + t];
            d0 = std::max(d0, (double) fabs(gv - rv));
        }
    printf("conv1d+snake stage: max abs diff = %.6g (h ne: %d %d %d)\n", d0, (int)h->ne[0], (int)h->ne[1], (int)h->ne[2]);

    std::vector<float> yout(ggml_nelements(y));
    ggml_backend_tensor_get(y, yout.data(), 0, yout.size() * sizeof(float));

    // reference
    std::vector<float> refc;
    ref_conv1d(input, CIN, T, wt, bias, COUT, K, refc);
    for (auto& v : refc) v = snakef(v, a_snake);
    std::vector<float> refup;
    ref_conv_transpose1d(refc, COUT, T, wtt, COUT, KT, STRIDE, refup);

    int Tout = (int) y->ne[0];
    int Coutg = (int) y->ne[1];
    int Tref = (int) refup.size() / COUT;
    printf("ggml out: Tout=%d Cout=%d | ref: Tout=%d\n", Tout, Coutg, Tref);
    double maxdiff = 0.0;
    int Tcmp = std::min(Tout, Tref);
    for (int co = 0; co < COUT && co < Coutg; co++)
        for (int t = 0; t < Tcmp; t++) {
            float gv = yout[co * Tout + t];
            float rv = refup[co * Tref + t];
            maxdiff = std::max(maxdiff, (double) fabs(gv - rv));
        }
    printf("max abs diff = %.6g\n", maxdiff);
    printf("%s\n", maxdiff < 1e-3 ? "PROBE PASS: vocoder op chain numerically correct in ggml (f16 im2col precision)"
                                  : "PROBE FAIL: precision mismatch");
    ggml_backend_free(backend);
    ggml_free(ctx);
    return maxdiff < 1e-3 ? 0 : 1;
}
