#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Tensor = ggml_tensor *;
using std::string;
using Floats = std::vector<float>;
const string root = "/tmp/caramel-ref/";

inline nlohmann::json manifest(const string &file) {
    return nlohmann::json::parse(std::ifstream(root + file));
}

inline Floats read_f32(const string &file, size_t count) {
    std::ifstream in(file, std::ios::binary);
    Floats data(count);
    if (!in.read(reinterpret_cast<char *>(data.data()), count * sizeof(float)) || in.peek() != EOF)
        throw std::runtime_error("Missing or incorrect size: " + file);
    return data;
}

inline void set(Tensor t, const Floats &data) {
    if (data.size() * sizeof(float) != ggml_nbytes(t))
        throw std::runtime_error("Tensor size mismatch");
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

inline Floats get(Tensor t) {
    GGML_ASSERT(ggml_is_contiguous(t));
    Floats data(ggml_nelements(t));
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    return data;
}

inline bool check(const string &name, Tensor t) {
    auto got = get(t);
    auto ref = read_f32(name + ".f32", got.size());
    float diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float error = std::abs(got[i] - ref[i]);
        diff = std::isfinite(error) ? std::max(diff, error) : INFINITY;
    }
    bool ok = diff < 2e-3f;
    printf("%s max abs diff %.9g  %s\n", name.c_str(), diff, ok ? "PASS" : "FAIL");
    return ok;
}

struct Model {
    ggml_context *ctx = ggml_init({64u << 20, nullptr, true});
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 65536, false);
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buffer = nullptr;
    std::map<string, Tensor> weights;
    std::map<string, Tensor> files;
    Tensor cosine, sine;

    Tensor input(const string &name, int width, int seq) {
        return files[name + ".f32"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, seq);
    }

    Model(const string &task, int seq) {
        ggml_backend_cpu_set_n_threads(backend, 4);
        auto specs = manifest(task + "_weights_manifest.json");
        for (auto &[name, spec] : specs.items()) {
            auto dims = spec.at("shape").get<std::vector<int>>();
            // Torch [out,in] and ggml [in,out] share the offset k + in*o.
            Tensor w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dims.back(),
                                          dims.size() == 1 ? 1 : dims.front());
            // The two flow input projections use abbreviated manifest keys.
            auto dot = name.rfind('.');
            string suffix = name.substr(dot);
            if (suffix == ".w") suffix = ".weight";
            if (suffix == ".b") suffix = ".bias";
            string key = name.substr(0, dot) + suffix;
            weights[key] = files[spec.at("file").get<string>()] = w;
        }
        cosine = input("rope_cos_full", 64, 512);
        sine = input("rope_sin_full", 64, 512);
        auto prefix = [&](Tensor table) {
            return ggml_view_2d(ctx, table, 64, seq, table->nb[1], 0);
        };
        cosine = prefix(cosine);
        sine = prefix(sine);
    }

    ~Model() {
        ggml_backend_buffer_free(buffer);
        ggml_backend_free(backend);
        ggml_free(ctx);
    }

    void allocate(Tensor output) {
        ggml_build_forward_expand(graph, output);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("CPU allocation failed");
        for (auto &[file, t] : files)
            set(t, read_f32(root + file, ggml_nelements(t)));
    }

    void run() {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Graph computation failed");
    }

    Tensor linear(Tensor x, const string &name) {
        Tensor y = ggml_mul_mat(ctx, weights.at(name + ".weight"), x);
        auto bias = weights.find(name + ".bias");
        return bias == weights.end() ? y : ggml_add(ctx, y, bias->second);
    }

    Tensor norm(Tensor x, const string &name) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), weights.at(name + ".weight"));
    }

    // [128, positions, heads, batch]. Broadcast each RoPE row over heads and batch.
    Tensor rotate(Tensor x) {
        auto half = [&](int offset) {
            return ggml_cont(ctx, ggml_view_4d(ctx, x, 64, x->ne[1], x->ne[2], x->ne[3],
                                              x->nb[1], x->nb[2], x->nb[3], offset*sizeof(float)));
        };
        Tensor a = half(0), b = half(64);
        Tensor left = ggml_sub(ctx, ggml_mul(ctx, a, cosine), ggml_mul(ctx, b, sine));
        Tensor right = ggml_add(ctx, ggml_mul(ctx, b, cosine), ggml_mul(ctx, a, sine));
        return ggml_concat(ctx, left, right, 0);
    }

    struct KV { Tensor k, v; };
    std::map<string, std::vector<KV>> cache;

    Tensor stack(Tensor x, const string &name, int depth, Tensor mask = nullptr) {
        const int seq = x->ne[1], batch = x->ne[2];
        for (int i = 0; i < depth; ++i) {
            string p = name + ".layers." + std::to_string(i) + ".";
            Tensor z = norm(x, p + "input_layernorm");
            Tensor qkv = linear(z, p + "self_attn.qkv");
            auto heads = [&](int first, int count) {
                // Split fused features and swap head and position axes.
                return ggml_cont(ctx, ggml_view_4d(ctx, qkv, 128, seq, count, batch,
                    qkv->nb[1], 128*sizeof(float), qkv->nb[2], first*128*sizeof(float)));
            };
            Tensor q = heads(0, 16), k = heads(16, 2), v = heads(18, 2);
            if (name != "residual_lm") {
                q = rotate(q);
                k = rotate(k);
            }
            if (mask) {
                // Fresh positions [0,count) fill the entire active cache in order.
                // Retain the contiguous K/V outputs directly as the layer's cache.
                cache[name].push_back({k, v});
            }
            // mul_mat broadcasts each KV head over its group of eight queries.
            Tensor scores = ggml_mul_mat(ctx, k, q);
            Tensor probs = ggml_soft_max_ext(ctx, scores, mask, 1.f/std::sqrt(128.f), 0);
            Tensor vt = ggml_cont(ctx, ggml_transpose(ctx, v));
            Tensor attn = ggml_mul_mat(ctx, vt, probs);
            attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3));
            attn = ggml_reshape_3d(ctx, attn, 2048, seq, batch);
            x = ggml_add(ctx, x, linear(attn, p + "self_attn.o_proj"));

            z = norm(x, p + "post_attention_layernorm");
            Tensor gu = linear(z, p + "mlp.gate_up");
            int ff = gu->ne[0]/2;
            auto part = [&](int offset) {
                return ggml_cont(ctx, ggml_view_3d(ctx, gu, ff, seq, batch,
                                                   gu->nb[1], gu->nb[2], offset*sizeof(float)));
            };
            Tensor act = ggml_mul(ctx, ggml_silu(ctx, part(0)), part(ff));
            x = ggml_add(ctx, x, linear(act, p + "mlp.down_proj"));
        }
        return norm(x, name + ".norm");
    }
};
