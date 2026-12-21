#include "caramel.hpp"

// ggml_round on this CPU backend uses roundf (ties away from zero).
// Match torch.round's ties-to-even behavior inside the graph.
static void round_even(Tensor dst, const ggml_tensor *src, int, int, void *) {
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
    auto in = static_cast<const float *>(src->data);
    auto out = static_cast<float *>(dst->data);
    for (int64_t i = 0; i < ggml_nelements(src); ++i)
        out[i] = std::nearbyint(in[i]);
}

int main() try {
    constexpr int count = 6;
    Model m("assim", count);
    auto c = m.ctx;
    Tensor speech = m.input("assim_in_speech", 2048, count);
    Tensor mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, count, count);
    Tensor h = m.stack(speech, "base_lm", 14, mask);
    Tensor z = ggml_scale(c, ggml_tanh(c, m.linear(h, "fsq_layer.in_proj")), 9.f);
    z = ggml_map_custom1(c, z, round_even, 1, nullptr);
    h = m.linear(ggml_scale(c, z, 1.f/9.f), "fsq_layer.out_proj");

    Tensor fused = m.linear(ggml_concat(c, h, speech, 0), "fusion_concat_proj");
    Tensor res = m.stack(fused, "residual_lm", 4, mask);
    auto last = [&](Tensor t) {
        return ggml_view_2d(c, t, 2048, 1, t->nb[1], (count-1)*t->nb[1]);
    };
    Tensor h_last = last(h), res_last = last(res);
    Tensor keys = m.cache.at("base_lm").front().k;
    Tensor k0 = ggml_view_2d(c, keys, 128, count, keys->nb[1], 0);
    ggml_build_forward_expand(m.graph, k0);
    ggml_build_forward_expand(m.graph, h_last);
    m.allocate(res_last);

    Floats causal(count*count, 0.f);
    for (int query = 0; query < count; ++query)
        for (int key = query+1; key < count; ++key)
            causal[query*count + key] = -INFINITY;
    set(mask, causal);
    m.run();

    bool ok = check(root + "assim_ref_kcache_l0h0", k0);
    ok &= check(root + "assim_ref_h", h_last);
    ok &= check(root + "assim_ref_res", res_last);
    printf("assimilate %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
} catch (const std::exception &e) {
    fprintf(stderr, "assimilate FAIL: %s\n", e.what());
    return 1;
}
