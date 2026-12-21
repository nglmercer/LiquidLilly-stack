#pragma once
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

struct Hidden { Tensor h, res; };

inline Hidden assimilate(Model &m, Tensor speech, Tensor mask, Tensor positions = nullptr) {
    auto c = m.ctx;
    int count = speech->ne[1];
    Tensor h = m.stack(speech, "base_lm", 14, mask, positions);
    Tensor z = ggml_scale(c, ggml_tanh(c, m.linear(h, "fsq_layer.in_proj")), 9.f);
    z = ggml_map_custom1(c, z, round_even, 1, nullptr);
    h = m.linear(ggml_scale(c, z, 1.f/9.f), "fsq_layer.out_proj");

    Tensor fused = m.linear(ggml_concat(c, h, speech, 0), "fusion_concat_proj");
    Tensor res = m.stack(fused, "residual_lm", 4, mask, positions);
    auto last = [&](Tensor t) {
        return ggml_view_2d(c, t, 2048, 1, t->nb[1], (count-1)*t->nb[1]);
    };
    return {last(h), last(res)};
}
