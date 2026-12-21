// Validation: LiquidLilly YieldHead (causal interrupt classifier) in ggml.
// nn.TransformerEncoderLayer norm_first=True x4, width 1024, 16 heads dim 64,
// ff 4224 GELU, causal mask over S frames, learned positional embeddings,
// LayerNorm+Linear head. Inputs: layer-normed concatenated (m, p, h) projected 3*2048 -> 1024.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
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
    const int S = 10, W = 1024, FF = 4224, H = 16, D = 64, NL = 4, IN = 2048;
    char path[512];
    auto fp = [&](std::string n) {
        for (auto& c : n) if (c == '.') c = '_';
        snprintf(path, sizeof path, "%s/yieldw_%s.f32", dir, n.c_str());
        return std::string(path);
    };

    struct ggml_init_params params = { 512u*1024*1024, nullptr, true };
    ggml_context* ctx = ggml_init(params);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 20000, false);
    ggml_backend* backend = ggml_backend_cpu_init();

    // weights
    ggml_tensor* proj_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * IN, W);
    ggml_tensor* proj_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    ggml_tensor* pos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, 37);
    struct L {
        ggml_tensor *n1w, *n1b, *qkv_w, *qkv_b, *outw, *outb, *n2w, *n2b, *l1w, *l1b, *l2w, *l2b;
    };
    std::vector<L> ly(NL);
    for (int i = 0; i < NL; i++) {
        ly[i].n1w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        ly[i].n1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        // transformer encoder uses separate in_proj weight [3W, W] fused in torch as in_proj_weight
        ly[i].qkv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, 3 * W);
        ly[i].qkv_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * W);
        ly[i].outw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, W);
        ly[i].outb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        ly[i].n2w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        ly[i].n2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        ly[i].l1w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, FF);
        ly[i].l1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FF);
        ly[i].l2w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, FF, W);
        ly[i].l2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    }
    ggml_tensor* onw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    ggml_tensor* onb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    ggml_tensor* olw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, 1);
    ggml_tensor* olb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_tensor* im = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, IN, S);
    ggml_tensor* ip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, IN, S);
    ggml_tensor* ih = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, IN, S);

    // forward: normalize each input channel-wise (layer_norm over feature dim), concat, project
    auto ln_feat = [&](ggml_tensor* x) {
        return ggml_norm(ctx, x, 1e-5f); // zero mean unit var per row (feature vector)
    };
    ggml_tensor* xc = ggml_concat(ctx, ggml_concat(ctx, ln_feat(im), ln_feat(ip), 0), ln_feat(ih), 0); // [3*IN, S]
    ggml_tensor* cmask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
    ggml_tensor* x = ggml_add(ctx, ggml_mul_mat(ctx, proj_w, xc), ggml_reshape_2d(ctx, proj_b, W, 1));
    // add positions 0..S-1
    x = ggml_add(ctx, x, ggml_view_2d(ctx, pos, W, S, pos->nb[1], 0));

    auto layernorm = [&](ggml_tensor* t, ggml_tensor* w1d, ggml_tensor* b1d) {
        ggml_tensor* n = ggml_norm(ctx, t, 1e-5f);
        n = ggml_mul(ctx, n, ggml_reshape_2d(ctx, w1d, W, 1));
        return ggml_add(ctx, n, ggml_reshape_2d(ctx, b1d, W, 1));
    };

    for (int i = 0; i < NL; i++) {
        // pre-norm attention
        ggml_tensor* z = layernorm(x, ly[i].n1w, ly[i].n1b);
        ggml_tensor* qkv = ggml_add(ctx, ggml_mul_mat(ctx, ly[i].qkv_w, z), ggml_reshape_2d(ctx, ly[i].qkv_b, 3 * W, 1));
        // qkv rows: torch in_proj ordering is [q; k; v] each W rows
        ggml_tensor* attn_out = nullptr;
        for (int hh = 0; hh < H; hh++) {
            // extract head slice [D, S] at feature offset hh*D within each of q,k,v
            auto headslice = [&](int base) {
                ggml_tensor* t = ggml_view_2d(ctx, qkv, D, S, qkv->nb[1], (base + hh * D) * sizeof(float));
                return ggml_cont(ctx, t);
            };
            ggml_tensor* q = headslice(0);
            ggml_tensor* k = headslice(W);
            ggml_tensor* v = headslice(2 * W);
            ggml_tensor* scores = ggml_mul_mat(ctx, k, q); // [S_k, S_q]
            scores = ggml_scale(ctx, scores, 1.0f / sqrtf((float) D));
            scores = ggml_add(ctx, scores, cmask);
            ggml_tensor* probs = ggml_soft_max(ctx, scores);
            ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, v)); // [S, D]
            ggml_tensor* oh = ggml_mul_mat(ctx, vt, probs); // [D, S]
            if (!attn_out) attn_out = oh;
            else attn_out = ggml_concat(ctx, attn_out, oh, 0);
        }
        ggml_tensor* att = ggml_add(ctx, ggml_mul_mat(ctx, ly[i].outw, attn_out), ggml_reshape_2d(ctx, ly[i].outb, W, 1));
        x = ggml_add(ctx, x, att);
        // ff
        z = layernorm(x, ly[i].n2w, ly[i].n2b);
        z = ggml_add(ctx, ggml_mul_mat(ctx, ly[i].l1w, z), ggml_reshape_2d(ctx, ly[i].l1b, FF, 1));
        z = ggml_gelu(ctx, z);
        z = ggml_add(ctx, ggml_mul_mat(ctx, ly[i].l2w, z), ggml_reshape_2d(ctx, ly[i].l2b, W, 1));
        x = ggml_add(ctx, x, z);
    }
    x = layernorm(x, onw, onb);
    ggml_tensor* out = ggml_add(ctx, ggml_mul_mat(ctx, olw, x), ggml_reshape_2d(ctx, olb, 1, 1));
    ggml_build_forward_expand(gf, out);

    ggml_backend_alloc_ctx_tensors(ctx, backend);

    // fill weights: torch linear weight [out, in] -> ggml [in, out] transpose
    auto fill_linear = [&](ggml_tensor* t, const std::string& name) {
        std::vector<float> v = loadf32(fp(name));
        int in = t->ne[0], outn = t->ne[1];
        std::vector<float> tmp(v.size());
        for (int o = 0; o < outn; o++)
            for (int k = 0; k < in; k++)
                tmp[k + in * o] = v[o * in + k];
        ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size() * 4);
    };
    auto fill_1d = [&](ggml_tensor* t, const std::string& name) {
        std::vector<float> v = loadf32(fp(name));
        if ((int) v.size() != (int) ggml_nelements(t)) { fprintf(stderr, "size mismatch %s: %zu vs %d\n", name.c_str(), v.size(), (int) ggml_nelements(t)); exit(1); }
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
    };
    fill_linear(proj_w, "project.weight");
    fill_1d(proj_b, "project.bias");
    {
        // positions param [37, 1024] torch rows positions -> ggml [W, 37]
        std::vector<float> v = loadf32(fp("positions"));
        std::vector<float> tmp(v.size());
        for (int p2 = 0; p2 < 37; p2++)
            for (int f = 0; f < W; f++)
                tmp[f + W * p2] = v[p2 * W + f];
        ggml_backend_tensor_set(pos, tmp.data(), 0, tmp.size() * 4);
    }
    for (int i = 0; i < NL; i++) {
        char p2[48];
        snprintf(p2, sizeof p2, "blocks.%d.", i);
        std::string pre = p2;
        fill_1d(ly[i].n1w, pre + "norm1.weight"); fill_1d(ly[i].n1b, pre + "norm1.bias");
        // torch TransformerEncoderLayer fuses qkv in self_attn.in_proj_weight [3W, W]
        fill_linear(ly[i].qkv_w, pre + "self_attn.in_proj_weight");
        fill_1d(ly[i].qkv_b, pre + "self_attn.in_proj_bias");
        fill_linear(ly[i].outw, pre + "self_attn.out_proj.weight");
        fill_1d(ly[i].outb, pre + "self_attn.out_proj.bias");
        fill_1d(ly[i].n2w, pre + "norm2.weight"); fill_1d(ly[i].n2b, pre + "norm2.bias");
        fill_linear(ly[i].l1w, pre + "linear1.weight"); fill_1d(ly[i].l1b, pre + "linear1.bias");
        fill_linear(ly[i].l2w, pre + "linear2.weight"); fill_1d(ly[i].l2b, pre + "linear2.bias");
    }
    fill_1d(onw, "out.0.weight"); fill_1d(onb, "out.0.bias");
    fill_linear(olw, "out.1.weight"); fill_1d(olb, "out.1.bias");

    {
        std::vector<float> mv(S * S);
        for (int qy = 0; qy < S; qy++)
            for (int ky = 0; ky < S; ky++)
                mv[ky + S * qy] = ky > qy ? -1e9f : 0.0f;
        ggml_backend_tensor_set(cmask, mv.data(), 0, mv.size() * 4);
    }
    // inputs: torch [1, S, IN] contiguous s*IN+f matches ggml [IN, S] f+IN*s - same order
    for (auto& pair : {std::pair<ggml_tensor*, const char*>(im, "yield_in_m"), {ip, "yield_in_p"}, {ih, "yield_in_h"}}) {
        snprintf(path, sizeof path, "%s/%s.f32", dir, pair.second);
        std::vector<float> v = loadf32(path);
        ggml_backend_tensor_set(pair.first, v.data(), 0, v.size() * 4);
    }

    ggml_backend_graph_compute(backend, gf);
    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * 4);
    snprintf(path, sizeof path, "%s/yield_ref_out.f32", dir);
    std::vector<float> ref = loadf32(path);
    printf("ggml %zu vals ref %zu vals\n", got.size(), ref.size());
    double maxd = 0;
    for (size_t i = 0; i < std::min(got.size(), ref.size()); i++) maxd = std::max(maxd, (double) fabs(got[i] - ref[i]));
    printf("max abs diff %.6g; ggml %.5f %.5f ref %.5f %.5f\n", maxd, got[0], got[1], ref[0], ref[1]);
    printf("%s\n", maxd < 2e-3 ? "YIELD PASS" : "YIELD FAIL");
    return maxd < 2e-3 ? 0 : 1;
}
