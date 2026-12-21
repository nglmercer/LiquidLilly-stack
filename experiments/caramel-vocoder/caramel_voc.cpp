// Caramel-2 vocoder implemented in ggml - offline decode verification.
// Reference: liquidlilly/caramel.py Vocoder.decode(stream=False)
// Activations are [T, C] matrices (ne0 = time). Compares against ref_output.f32.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <algorithm>

static std::vector<float> loadf32(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    std::vector<float> v(n);
    if (fread(v.data(), 4, n, f) != (size_t) n) { fprintf(stderr, "read fail\n"); exit(1); }
    fclose(f);
    return v;
}

struct Voc {
    ggml_context* ctx;
    ggml_backend* backend;
    // weight tensors by name
    std::map<std::string, ggml_tensor*> W;

    ggml_tensor* get(const std::string& n) { return W.at(n); }
};

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "/tmp/caramel-ref";
    char path[512];

    const int T = 25;
    const int rates[6] = {8, 6, 5, 2, 2, 2};
    const int K7 = 7;

    struct ggml_init_params params = { 1024u * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(params);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 65536, false);
    ggml_backend* backend = ggml_backend_cpu_init();

    // simpler: allocate all tensors first in one ctx pass, fill after alloc.
    struct Spec { std::string name; int oc, ic, k; bool dw; };
    // read spec from manifest-driven list baked here
    std::vector<Spec> specs;
    auto add = [&](const char* n, int oc, int ic, int k, bool dw = false) {
        specs.push_back({n, oc, ic, k, dw});
    };
    add("in0.w", 64, 1, 7, true);     // depthwise: torch [64,1,7]
    add("in1.w", 2048, 64, 1);        // pointwise
    add("out.w", 1, 32, 7);
    const int ch[7] = {2048, 1024, 512, 256, 128, 64, 32};
    for (int i = 0; i < 6; i++) {
        char n[32];
        for (int j = 0; j < 3; j++) {
            snprintf(n, sizeof n, "b%d.r%d.w1", i, j); add(n, ch[i + 1], 1, 7, true);
            snprintf(n, sizeof n, "b%d.r%d.w3", i, j); add(n, ch[i + 1], ch[i + 1], 1);
        }
    }

    std::map<std::string, ggml_tensor*> W;
    for (auto& s : specs) {
        if (s.dw) W[s.name] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, 1, s.oc);
        else      W[s.name] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, s.ic, s.oc);
    }
    // convtranspose weights: torch [Cin,Cout,K] -> ggml [K,Cout,Cin] no flip
    std::map<std::string, ggml_tensor*> WT;
    for (int i = 0; i < 6; i++) {
        char n[32]; snprintf(n, sizeof n, "b%d.up_w", i);
        int kt = 2 * rates[i];
        WT[n] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kt, ch[i + 1], ch[i]);
    }
    // 1d params: biases [C], alphas [1,C]-ish, scale/bias
    auto new1 = [&](int n) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); };
    std::map<std::string, ggml_tensor*> P;
    auto addp = [&](const char* n, int c) { P[n] = new1(c); };
    addp("in0.b", 64); addp("in1.b", 2048); addp("out.b", 1);
    for (int i = 0; i < 6; i++) {
        char n[40];
        snprintf(n, sizeof n, "b%d.up_b", i); addp(n, ch[i + 1]);
        snprintf(n, sizeof n, "b%d.up_a", i); addp(n, ch[i]);
        snprintf(n, sizeof n, "b%d.sr_scale", i); addp(n, ch[i]);
        snprintf(n, sizeof n, "b%d.sr_bias", i); addp(n, ch[i]);
        for (int j = 0; j < 3; j++) {
            snprintf(n, sizeof n, "b%d.r%d.a0", i, j); addp(n, ch[i + 1]);
            snprintf(n, sizeof n, "b%d.r%d.a2", i, j); addp(n, ch[i + 1]);
            snprintf(n, sizeof n, "b%d.r%d.b1", i, j); addp(n, ch[i + 1]);
            snprintf(n, sizeof n, "b%d.r%d.b3", i, j); addp(n, ch[i + 1]);
        }
    }
    addp("out.a", 32);

    // input patches [T, 64]
    ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, 64);

    // ---- build graph ----
    // helpers operate on x [T, C] with ne0 = time
    auto bias2d = [&](ggml_tensor* b1d, int C) {
        return ggml_reshape_2d(ctx, b1d, 1, C);
    };
    // causal conv: x [T,Cin], weight w (already ggml layout), dilation, depthwise flag
    auto cconv = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b1d, int K, int dil, bool dw) -> ggml_tensor* {
        int pad = (K - 1) * dil;
        ggml_tensor* xp = ggml_pad_ext(ctx, x, pad, 0, 0, 0, 0, 0, 0, 0);
        ggml_tensor* y = dw ? ggml_conv_1d_dw(ctx, w, xp, 1, 0, dil)
                            : ggml_conv_1d(ctx, w, xp, 1, 0, dil);
        if (b1d) y = ggml_add(ctx, y, bias2d(b1d, (int) y->ne[1]));
        return y;
    };
    auto snake2 = [&](ggml_tensor* x, ggml_tensor* alpha1d, int C) -> ggml_tensor* {
        ggml_tensor* a = bias2d(alpha1d, C);
        ggml_tensor* ax = ggml_mul(ctx, x, a);
        ggml_tensor* s = ggml_sin(ctx, ax);
        s = ggml_mul(ctx, s, s);
        s = ggml_div(ctx, s, a); // eps omitted: alphas are O(1), matches reference to fp32 rounding
        return ggml_add(ctx, x, s);
    };

    // decode:
    // x = conv(conv(patches^T, in0), in1)  -- input is already [T, 64] = patches^T in torch terms
    ggml_tensor* x = cconv(inp, W["in0.w"], P["in0.b"], 7, 1, true);
    ggml_tensor* dbg_in0 = x;
    x = cconv(x, W["in1.w"], P["in1.b"], 1, 1, false);
    ggml_tensor* dbg_in1 = x;
    ggml_tensor* dbg_up0 = nullptr;
    ggml_tensor* dbg_b0 = nullptr;
    ggml_tensor* dbg_blocks[6] = {nullptr};
    ggml_set_name(dbg_in1, "dbg_in1");
    ggml_build_forward_expand(gf, dbg_in1);
    ggml_build_forward_expand(gf, dbg_in0);
    // check: depthwise conv output channel order - conv_1d_dw output [T, C]
    for (int i = 0; i < 6; i++) {
        char n[40];
        int Cin = ch[i], Cout = ch[i + 1];
        // x = snake(x * sr_scale + sr_bias, up_a)
        snprintf(n, sizeof n, "b%d.sr_scale", i);
        ggml_tensor* sc = bias2d(P[n], Cin);
        snprintf(n, sizeof n, "b%d.sr_bias", i);
        ggml_tensor* sb = bias2d(P[n], Cin);
        snprintf(n, sizeof n, "b%d.up_a", i);
        ggml_tensor* ua = P[n];
        x = snake2(ggml_add(ctx, ggml_mul(ctx, x, sc), sb), ua, Cin);
        // y = conv_transpose1d(x, up_w, stride=rate) ; x = y[:-rate] + up_b
        snprintf(n, sizeof n, "b%d.up_w", i);
        ggml_tensor* y = ggml_conv_transpose_1d(ctx, WT[n], x, rates[i], 0, 1);
        int Tout = (int) y->ne[0] - rates[i];
        y = ggml_cont(ctx, ggml_view_2d(ctx, y, Tout, y->ne[1], y->nb[1], 0));
        snprintf(n, sizeof n, "b%d.up_b", i);
        x = ggml_add(ctx, y, bias2d(P[n], Cout));
        if (i == 0) { ggml_set_name(x, "dbg_up0"); ggml_build_forward_expand(gf, x); dbg_up0 = x; }
        // resblocks dilations 1,3,9
        const int dils[3] = {1, 3, 9};
        for (int j = 0; j < 3; j++) {
            char r[40];
            snprintf(r, sizeof r, "b%d.r%d.", i, j);
            std::string rp = r;
            ggml_tensor* h = snake2(x, P[rp + "a0"], Cout);
            h = cconv(h, W[rp + "w1"], P[rp + "b1"], 7, dils[j], true);
            h = snake2(h, P[rp + "a2"], Cout);
            h = cconv(h, W[rp + "w3"], P[rp + "b3"], 1, 1, false);
            x = ggml_add(ctx, x, h);
        }
        if (i == 0) { ggml_set_name(x, "dbg_b0"); ggml_build_forward_expand(gf, x); dbg_b0 = x; }
        dbg_blocks[i] = x;
        char dn[16]; snprintf(dn, sizeof dn, "dbg_b%d", i);
        ggml_set_name(x, dn);
        ggml_build_forward_expand(gf, x);
    }
    // out: conv(snake(x, out.a), out) then tanh
    x = snake2(x, P["out.a"], 32);
    ggml_tensor* dbg_snakeout = x; ggml_build_forward_expand(gf, x);
    x = cconv(x, W["out.w"], P["out.b"], 7, 1, false);
    ggml_tensor* dbg_pretanh = x; ggml_build_forward_expand(gf, x);
    x = ggml_tanh(ctx, x);
    ggml_tensor* out = ggml_view_1d(ctx, x, x->ne[0], 0); // single channel: column 0 -> all time steps contiguous? ne0=T rows
    ggml_build_forward_expand(gf, out);

    ggml_backend_alloc_ctx_tensors(ctx, backend);

    // ---- fill weights (after graph build + alloc below) ----
    auto fpath = [&](std::string n) {
        for (auto& c : n) if (c == '.') c = '_';
        snprintf(path, sizeof path, "%s/%s.f32", dir, n.c_str());
        return std::string(path);
    };
    for (auto& s : specs) {
        std::vector<float> v = loadf32(fpath(s.name));
        // torch [OC,ICg,K] contiguous: oc*ICg*K + ic*K + k
        int ICg = s.dw ? 1 : s.ic;
        std::vector<float> tmp(v.size());
        if (s.dw) {
            // ggml [K,1,C] idx: k + K*c ; torch [C,1,K] idx: c*K + k ; flip kernel
            for (int c = 0; c < s.oc; c++)
                for (int k = 0; k < s.k; k++)
                    tmp[k + s.k * c] = v[c * s.k + k]; // ggml dw conv correlates like torch, no flip
        } else {
            // ggml conv correlates exactly like torch conv1d: direct copy, no flip
            for (int oc = 0; oc < s.oc; oc++)
                for (int ic = 0; ic < s.ic; ic++)
                    for (int k = 0; k < s.k; k++)
                        tmp[k + s.k * ic + s.k * s.ic * oc] = v[oc * ICg * s.k + ic * s.k + k];
        }
        ggml_backend_tensor_set(W[s.name], tmp.data(), 0, tmp.size() * 4);
    }
    for (auto& kv : WT) {
        // torch [Cin,Cout,K] idx: cin*(Cout*K)+co*K+k -> ggml [K,Cout,Cin] idx k+K*co+K*Cout*cin ; no flip
        int Cin = kv.first[1] == '0' ? 0 : 0; // derive from tensor shape instead
        int K = kv.second->ne[0], Cout = kv.second->ne[1], Cin2 = kv.second->ne[2];
        (void) Cin;
        std::vector<float> v = loadf32(fpath(kv.first));
        std::vector<float> tmp(v.size());
        for (int ci = 0; ci < Cin2; ci++)
            for (int co = 0; co < Cout; co++)
                for (int k = 0; k < K; k++)
                    tmp[k + K * co + K * Cout * ci] = v[ci * (Cout * K) + co * K + k];
        ggml_backend_tensor_set(kv.second, tmp.data(), 0, tmp.size() * 4);
    }
    for (auto& kv : P) {
        std::vector<float> v = loadf32(fpath(kv.first));
        ggml_backend_tensor_set(kv.second, v.data(), 0, v.size() * 4);
    }
    {
        std::vector<float> v = loadf32(fpath("input_patches"));
        // patches torch [1, T, 64] contiguous: t*64 + c ; ggml [T,64] ne0=T: idx c*T + t
        std::vector<float> tmp(v.size());
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 64; c++)
                tmp[c * T + t] = v[t * 64 + c];
        ggml_backend_tensor_set(inp, tmp.data(), 0, tmp.size() * 4);
    }


    ggml_backend_graph_compute(backend, gf);

    // debug in1 stage: ref is torch [1, 2048, 25] contiguous c*T+t
    {
        std::vector<float> h(ggml_nelements(dbg_in1));
        ggml_backend_tensor_get(dbg_in1, h.data(), 0, h.size() * 4);
        std::vector<float> r0 = loadf32(fpath("ref_after_in0"));
        std::vector<float> h0(ggml_nelements(dbg_in0));
        ggml_backend_tensor_get(dbg_in0, h0.data(), 0, h0.size() * 4);
        double md0 = 0;
        for (int i = 0; i < (int)std::min(h0.size(), r0.size()); i++) md0 = std::max(md0, (double)fabs(h0[i]-r0[i]));
        printf("in0 stage max diff %.6g ; ggml %.4f %.4f %.4f ref %.4f %.4f %.4f\n",
               md0, h0[0], h0[1], h0[2], r0[0], r0[1], r0[2]);
        std::vector<float> r = loadf32(fpath("ref_after_in1"));
        printf("in1 stage: ggml ne %d x %d, ref size %d\n", (int)dbg_in1->ne[0], (int)dbg_in1->ne[1], (int)r.size());
        double md = 0;
        for (int i = 0; i < (int)std::min(h.size(), r.size()); i++) md = std::max(md, (double)fabs(h[i]-r[i]));
        printf("in1 raw-order max diff %.6g ; sample vals ggml %.4f %.4f %.4f ref %.4f %.4f %.4f\n",
               md, h[0], h[1], h[2], r[0], r[1], r[2]);
    }

    if (dbg_up0) {
        std::vector<float> h(ggml_nelements(dbg_up0)), r = loadf32(fpath("ref_after_up0"));
        ggml_backend_tensor_get(dbg_up0, h.data(), 0, h.size() * 4);
        double md = 0; for (int i = 0; i < (int)std::min(h.size(), r.size()); i++) md = std::max(md, (double)fabs(h[i]-r[i]));
        printf("up0: ggml %dx%d ref %d vals, max diff %.6g\n", (int)dbg_up0->ne[0], (int)dbg_up0->ne[1], (int)r.size(), md);
    }
    if (dbg_b0) {
        std::vector<float> h(ggml_nelements(dbg_b0)), r = loadf32(fpath("ref_after_b0"));
        ggml_backend_tensor_get(dbg_b0, h.data(), 0, h.size() * 4);
        double md = 0; for (int i = 0; i < (int)std::min(h.size(), r.size()); i++) md = std::max(md, (double)fabs(h[i]-r[i]));
        printf("b0: max diff %.6g\n", md);
    }

    for (int i = 0; i < 6; i++) {
        if (!dbg_blocks[i]) continue;
        char rn[48]; snprintf(rn, sizeof rn, "ref_after_b%d", i);
        std::vector<float> h(ggml_nelements(dbg_blocks[i])), r = loadf32(fpath(rn));
        ggml_backend_tensor_get(dbg_blocks[i], h.data(), 0, h.size() * 4);
        if (h.size() != r.size()) { printf("b%d SIZE MISMATCH ggml %zu ref %zu\n", i, h.size(), r.size()); continue; }
        double md = 0, rr = 0, ee = 0;
        for (size_t k = 0; k < h.size(); k++) { md = std::max(md, (double)fabs(h[k]-r[k])); rr += r[k]*r[k]; ee += (h[k]-r[k])*(h[k]-r[k]); }
        printf("b%d: max diff %.6g snr %.1f dB\n", i, md, 10*log10(rr/fmax(ee,1e-20)));
    }

    {
        std::vector<float> h(ggml_nelements(dbg_snakeout)), r = loadf32(fpath("ref_snakeout"));
        ggml_backend_tensor_get(dbg_snakeout, h.data(), 0, h.size() * 4);
        printf("snakeout sizes ggml %zu ref %zu shape %dx%d\n", h.size(), r.size(), (int)dbg_snakeout->ne[0], (int)dbg_snakeout->ne[1]);
        double md = 0; for (size_t k = 0; k < std::min(h.size(), r.size()); k++) md = std::max(md, (double)fabs(h[k]-r[k]));
        printf("snakeout max diff %.6g; vals ggml %.4f %.4f ref %.4f %.4f\n", md, h[0], h[1], r[0], r[1]);
        std::vector<float> h2(ggml_nelements(dbg_pretanh)), r2 = loadf32(fpath("ref_pretanh"));
        ggml_backend_tensor_get(dbg_pretanh, h2.data(), 0, h2.size() * 4);
        double md2 = 0; for (size_t k = 0; k < std::min(h2.size(), r2.size()); k++) md2 = std::max(md2, (double)fabs(h2[k]-r2[k]));
        printf("pretanh max diff %.6g shape %dx%d; vals ggml %.4f %.4f ref %.4f %.4f\n", md2, (int)dbg_pretanh->ne[0], (int)dbg_pretanh->ne[1], h2[0], h2[1], r2[0], r2[1]);
    }

    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * 4);
    std::vector<float> ref = loadf32(fpath("ref_output"));
    printf("ggml samples: %d, ref samples: %d\n", (int) got.size(), (int) ref.size());
    double maxd = 0, sumsq = 0, refsq = 0;
    int n = std::min(got.size(), ref.size());
    for (int i = 0; i < n; i++) {
        maxd = std::max(maxd, (double) fabs(got[i] - ref[i]));
        sumsq += (got[i] - ref[i]) * (got[i] - ref[i]);
        refsq += ref[i] * ref[i];
    }
    double relerr = sqrt(sumsq / std::max(refsq, 1e-12));
    printf("max abs diff = %.6g, relative L2 error = %.6g\n", maxd, relerr);
    { FILE* f = fopen("/tmp/caramel-ref/got_output.f32", "wb"); fwrite(got.data(), 4, got.size(), f); fclose(f); }
    printf("%s\n", (maxd < 2e-3 && relerr < 1e-2) ? "VOCODER PASS" : "VOCODER FAIL");
    ggml_backend_free(backend);
    ggml_free(ctx);
    return (maxd < 2e-3 && relerr < 1e-2) ? 0 : 1;
}
