#pragma once
#include "caramel.hpp"

struct Vocoder {
    std::vector<std::pair<Tensor, Tensor>> histories;

    Tensor decode(Model &m, Tensor patch) {
        auto c = m.ctx;
        auto specs = manifest("manifest.json");
        // Reverse torch axes for ggml. Channel parameters broadcast as [1,C].
        auto param = [&](const string &name) {
            const auto &spec = specs.at(name);
            auto d = spec.at("shape").get<std::vector<int>>();
            Tensor t = d.size() == 1 ? ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, d[0])
                                     : ggml_new_tensor_3d(c, GGML_TYPE_F32, d[2], d[1], d[0]);
            m.files[spec.at("file").get<string>()] = t;
            return t;
        };
        auto slice = [&](Tensor x, int start, int length) {
            return ggml_cont(c, ggml_view_2d(c, x, length, x->ne[1], x->nb[1], start*x->nb[0]));
        };
        auto save = [&](Tensor old, Tensor x) {
            Tensor tail = slice(x, x->ne[0]-old->ne[0], old->ne[0]);
            ggml_build_forward_expand(m.graph, tail);
            histories.emplace_back(old, tail);
        };
        auto conv = [&](Tensor x, string name, string suffix = "", int dilation = 1) {
            Tensor w = param(name + "w" + suffix);
            int pad = (w->ne[0]-1)*dilation;
            if (pad) {
                Tensor old = ggml_new_tensor_2d(c, GGML_TYPE_F32, pad, x->ne[1]);
                x = ggml_concat(c, old, x, 0);
                save(old, x); // Include previous history when the patch is shorter than pad.
            }
            Tensor y = w->ne[1] == 1 ? ggml_conv_1d_dw(c, w, x, 1, 0, dilation)
                                      : ggml_conv_1d(c, w, x, 1, 0, dilation);
            return ggml_add(c, y, param(name + "b" + suffix));
        };
        auto snake = [&](Tensor x, string name) {
            Tensor a = param(name);
            Tensor s = ggml_sin(c, ggml_mul(c, x, a));
            return ggml_add(c, x, ggml_div(c, ggml_sqr(c, s), ggml_scale_bias(c, a, 1, 1e-9f)));
        };

        Tensor x = ggml_cont(c, ggml_transpose(c, patch));
        x = conv(conv(x, "in0."), "in1.");
        int i = 0;
        for (int rate : {8, 6, 5, 2, 2, 2}) {
            string b = "b" + std::to_string(i++) + ".";
            x = ggml_add(c, ggml_mul(c, x, param(b+"sr_scale")), param(b+"sr_bias"));
            x = snake(x, b+"up_a");
            Tensor y = ggml_conv_transpose_1d(c, param(b+"up_w"), x, rate, 0, 1);
            Tensor old = ggml_new_tensor_2d(c, GGML_TYPE_F32, rate, y->ne[1]);
            save(old, y);
            Tensor head = ggml_add(c, slice(y, 0, rate), old);
            x = ggml_concat(c, head, slice(y, rate, y->ne[0]-2*rate), 0);
            x = ggml_add(c, x, param(b+"up_b"));
            int j = 0;
            for (int dilation : {1, 3, 9}) {
                string r = b + "r" + std::to_string(j++) + ".";
                Tensor h = conv(snake(x, r+"a0"), r, "1", dilation);
                x = ggml_add(c, x, conv(snake(h, r+"a2"), r, "3"));
            }
        }
        return ggml_tanh(c, conv(snake(x, "out.a"), "out."));
    }

    void reset() {
        for (auto &h : histories) set(h.first, Floats(ggml_nelements(h.first)));
    }

    void advance() {
        for (auto &[old, tail] : histories) ggml_backend_tensor_copy(tail, old);
    }
};
