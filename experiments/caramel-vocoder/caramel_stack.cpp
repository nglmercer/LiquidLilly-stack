// Validation: one bidirectional transformer stack pass (feat_encoder.encoder, 12 layers,
// width 1024, 16 q heads + 2 kv heads x dim 128, RoPE, RMSNorm, SwiGLU) in ggml
// vs the PyTorch reference on real Caramel weights.
// Layout: activations [width, seq] (ne0 = features), weights ggml [in, out] transposed from torch.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cmath>
#include <cstring>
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
    if (fread(v.data(), 4, n, f) != (size_t) n) exit(1);
    fclose(f);
    return v;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "/tmp/caramel-ref";
    const int W = 1024, S = 8, NL = 12, H = 16, HKV = 2, D = 128, FF = 4096;
    char path[512];
    auto fpath = [&](std::string n) {
        for (auto& c : n) if (c == '.') c = '_';
        snprintf(path, sizeof path, "%s/stack_%s.f32", dir, n.c_str());
        return std::string(path);
    };

    struct ggml_init_params params = { 1024u*1024*1024, nullptr, true };
    ggml_context* ctx = ggml_init(params);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 40000, false);
    ggml_backend* backend = ggml_backend_cpu_init();

    // weight tensors: ggml layout [in, out] for linears (transposed copy of torch [out, in])
    struct L {
        ggml_tensor *ln1, *qkv, *o, *ln2, *gate_up, *down;
    };
    std::vector<L> layers(NL);
    for (int i = 0; i < NL; i++) {
        char p[64];
        snprintf(p, sizeof p, "feat_encoder.encoder.layers.%d.", i);
        std::string pre = p;
        layers[i].ln1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        layers[i].qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, 2560);
        layers[i].o   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, W);
        layers[i].ln2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        layers[i].gate_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, 8192);
        layers[i].down    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, FF, W);
        (void) pre;
    }
    ggml_tensor* fnorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    ggml_tensor* rope_cos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, S);
    ggml_tensor* rope_sin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, S);
    ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, S);

    // ---- build graph ----
    auto linear = [&](ggml_tensor* x, ggml_tensor* wt) {
        return ggml_mul_mat(ctx, wt, x);
    };
    auto rmsnorm = [&](ggml_tensor* x, ggml_tensor* w1d) {
        ggml_tensor* n = ggml_rms_norm(ctx, x, 1e-5f);
        return ggml_mul(ctx, n, ggml_reshape_2d(ctx, w1d, W, 1));
    };

    // rope application for a [D, S] head tensor with positions 0..S-1:
    // out[:64] = left*cos - right*sin ; out[64:] = right*cos + left*sin
    // cos/sin are [64, S] with position columns.
    auto rope_apply = [&](ggml_tensor* xh) -> ggml_tensor* {
        // xh [128, S]
        ggml_tensor* left  = ggml_view_2d(ctx, xh, 64, S, xh->nb[1], 0);
        ggml_tensor* right = ggml_view_2d(ctx, xh, 64, S, xh->nb[1], 64 * sizeof(float));
        ggml_tensor* lc = ggml_mul(ctx, ggml_cont(ctx, left), rope_cos);
        ggml_tensor* rs = ggml_mul(ctx, ggml_cont(ctx, right), rope_sin);
        ggml_tensor* rc = ggml_mul(ctx, ggml_cont(ctx, right), rope_cos);
        ggml_tensor* ls = ggml_mul(ctx, ggml_cont(ctx, left), rope_sin);
        ggml_tensor* top = ggml_sub(ctx, lc, rs);
        ggml_tensor* bot = ggml_add(ctx, rc, ls);
        return ggml_concat(ctx, top, bot, 0); // concat along ne0 -> [128, S]
    };

    ggml_tensor* x = inp;
    for (int i = 0; i < NL; i++) {
        // attention
        ggml_tensor* z = rmsnorm(x, layers[i].ln1);
        ggml_tensor* qkv = linear(z, layers[i].qkv); // [2560, S]
        // reshape to [128, 20, S]: heads dim1; q heads 0-15, k 16-17, v 18-19
        ggml_tensor* qkv3 = ggml_reshape_3d(ctx, qkv, D, 20, S);
        // attention output accumulator [2048, S] built per q head
        ggml_tensor* heads_out = nullptr;
        for (int h = 0; h < H; h++) {
            ggml_tensor* qh = ggml_cont(ctx, ggml_view_3d(ctx, qkv3, D, 1, S, qkv3->nb[1], qkv3->nb[2], h * qkv3->nb[1]));
            qh = ggml_reshape_2d(ctx, qh, D, S);
            int kvh = h / (H / HKV);
            ggml_tensor* kh = ggml_cont(ctx, ggml_view_3d(ctx, qkv3, D, 1, S, qkv3->nb[1], qkv3->nb[2], (16 + kvh) * qkv3->nb[1]));
            kh = ggml_reshape_2d(ctx, kh, D, S);
            ggml_tensor* vh = ggml_cont(ctx, ggml_view_3d(ctx, qkv3, D, 1, S, qkv3->nb[1], qkv3->nb[2], (18 + kvh) * qkv3->nb[1]));
            vh = ggml_reshape_2d(ctx, vh, D, S);
            // rope on q and k
            qh = rope_apply(qh);
            kh = rope_apply(kh);
            // scores = k^T q / sqrt(D): mul_mat(kh, qh) -> [S, S] (keys x queries)
            ggml_tensor* scores = ggml_mul_mat(ctx, kh, qh);
            scores = ggml_scale(ctx, scores, 1.0f / sqrtf((float) D));
            ggml_tensor* probs = ggml_soft_max(ctx, scores);
            // out = v @ probs: store v transposed [S, D] then mul_mat(vt?, ...)
            // use trick: out^T = probs^T v^T -> compute mul_mat(probs, v_transposed_hmm)
            // simpler: out[d, j] = sum_s vh[d, s] probs[s, j]
            //        = mul_mat(vh_T?, probs) where mul_mat(a,b)[i,j] = a_col_i . b_col_j
            // with a = vh transposed to [S, D]: a_col_i(d-th column) = vh row d over positions
            ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, vh)); // [S, D]
            ggml_tensor* oh = ggml_mul_mat(ctx, vt, probs); // [D, S]
            if (!heads_out) heads_out = oh;
            else heads_out = ggml_concat(ctx, heads_out, oh, 0);
        }
        // heads_out: [128*16=2048, S] concatenated along feature dim in head order - matches torch reshape
        ggml_tensor* attn = linear(heads_out, layers[i].o);
        x = ggml_add(ctx, x, attn);
        // mlp
        z = rmsnorm(x, layers[i].ln2);
        ggml_tensor* gu = linear(z, layers[i].gate_up); // [8192, S]
        ggml_tensor* g = ggml_view_2d(ctx, gu, FF, S, gu->nb[1], 0);
        ggml_tensor* u = ggml_view_2d(ctx, gu, FF, S, gu->nb[1], FF * sizeof(float));
        ggml_tensor* act = ggml_mul(ctx, ggml_silu(ctx, ggml_cont(ctx, g)), ggml_cont(ctx, u));
        x = ggml_add(ctx, x, linear(act, layers[i].down));
    }
    x = rmsnorm(x, fnorm);
    ggml_tensor* out = x;
    ggml_build_forward_expand(gf, out);

    ggml_backend_alloc_ctx_tensors(ctx, backend);

    // ---- fill weights: transpose torch [out, in] -> ggml [in, out] ----
    auto fill_linear = [&](ggml_tensor* t, const std::string& name) {
        std::vector<float> v = loadf32(fpath(name));
        int in = t->ne[0], outn = t->ne[1];
        std::vector<float> tmp(v.size());
        // torch idx: o*in + k ; ggml idx: k + in*o
        for (int o = 0; o < outn; o++)
            for (int k = 0; k < in; k++)
                tmp[k + in * o] = v[o * in + k];
        ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size() * 4);
    };
    auto fill_1d = [&](ggml_tensor* t, const std::string& name) {
        std::vector<float> v = loadf32(fpath(name));
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
    };
    for (int i = 0; i < NL; i++) {
        char p[64];
        snprintf(p, sizeof p, "feat_encoder.encoder.layers.%d.", i);
        std::string pre = p;
        fill_1d(layers[i].ln1, pre + "input_layernorm.weight");
        fill_linear(layers[i].qkv, pre + "self_attn.qkv.weight");
        fill_linear(layers[i].o, pre + "self_attn.o_proj.weight");
        fill_1d(layers[i].ln2, pre + "post_attention_layernorm.weight");
        fill_linear(layers[i].gate_up, pre + "mlp.gate_up.weight");
        fill_linear(layers[i].down, pre + "mlp.down_proj.weight");
    }
    fill_1d(fnorm, "feat_encoder.encoder.norm.weight");
    {
        // rope tables: python exported [S, 64] rows positions -> ggml [64, S] transpose
        std::vector<float> c = loadf32(std::string(dir) + "/rope_cos.f32");
        std::vector<float> s = loadf32(std::string(dir) + "/rope_sin.f32");
        std::vector<float> tc(c.size()), ts(s.size());
        for (int pos = 0; pos < S; pos++)
            for (int d2 = 0; d2 < 64; d2++) {
                tc[d2 + 64 * pos] = c[pos * 64 + d2];
                ts[d2 + 64 * pos] = s[pos * 64 + d2];
            }
        ggml_backend_tensor_set(rope_cos, tc.data(), 0, tc.size() * 4);
        ggml_backend_tensor_set(rope_sin, ts.data(), 0, ts.size() * 4);
    }
    {
        // input torch [1, S, W] contiguous s*W + f -> ggml [W, S] idx f + W*s : same linear order!
        std::vector<float> v = loadf32(std::string(dir) + "/stack_input.f32");
        ggml_backend_tensor_set(inp, v.data(), 0, v.size() * 4);
    }

    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * 4);
    std::vector<float> ref = loadf32(std::string(dir) + "/stack_ref_output.f32");
    printf("ggml out %zu vals, ref %zu vals\n", got.size(), ref.size());
    double maxd = 0, rr = 0, ee = 0;
    for (size_t i = 0; i < std::min(got.size(), ref.size()); i++) {
        maxd = std::max(maxd, (double) fabs(got[i] - ref[i]));
        rr += ref[i] * ref[i];
        ee += (got[i] - ref[i]) * (got[i] - ref[i]);
    }
    printf("max abs diff %.6g, snr %.1f dB\n", maxd, 10 * log10(rr / fmax(ee, 1e-20)));
    printf("%s\n", maxd < 2e-3 ? "STACK PASS" : "STACK FAIL");
    return maxd < 2e-3 ? 0 : 1;
}
