#include "caramel.hpp"
#include <filesystem>

const string flow = "feat_decoder.estimator.";

Floats sinusoid(float t) {
    Floats x(1024);
    const float rate = -std::log(10000.0) / 511;
    for (int i = 0; i < 512; ++i) {
        float a = (1000.f * t) * std::exp(i * rate);
        x[i] = std::sin(a);
        x[512+i] = std::cos(a);
    }
    return x;
}

int main() try {
    Model m("flow", 11);
    auto c = m.ctx;
    auto embed = [&](Tensor x, const string &name) {
        Tensor z = m.linear(x, flow + name + ".linear_1");
        return m.linear(ggml_silu(c, z), flow + name + ".linear_2");
    };
    Tensor time = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1024);
    Tensor zero = ggml_dup_tensor(c, time);
    Tensor emb = ggml_add(c, embed(time, "time_mlp"), embed(zero, "delta_time_mlp"));
    Tensor h = m.linear(m.input("flow_in_h", 2048, 1), "lm_to_dit_proj");
    Tensor res = m.linear(m.input("flow_in_res", 2048, 1), "res_to_dit_proj");
    Tensor mu = ggml_add(c, ggml_concat(c, h, res, 1), m.input("flow_in_delta", 1024, 2));
    Tensor blank = ggml_dup_tensor(c, mu);
    mu = ggml_concat(c, mu, blank, 2);
    Tensor cond = m.linear(m.input("flow_in_previous", 64, 4), flow + "cond_proj");
    Tensor x = m.input("flow_in_noise", 64, 4);
    auto twice = [&](Tensor a) { return ggml_concat(c, a, a, 2); };
    Tensor seq = ggml_concat(c, mu, twice(emb), 1);
    seq = ggml_concat(c, seq, twice(cond), 1);
    seq = ggml_concat(c, seq, twice(m.linear(x, flow + "in_proj")), 1);
    Tensor decoded = m.stack(seq, flow + "decoder", 12);
    Tensor tail = ggml_view_3d(c, decoded, 1024, 4, 2, decoded->nb[1], decoded->nb[2],
                               (decoded->ne[1]-4)*decoded->nb[1]);
    Tensor pred = m.linear(ggml_cont(c, tail), flow + "out_proj");
    Tensor pos = ggml_view_2d(c, pred, 64, 4, pred->nb[1], 0);
    Tensor neg = ggml_view_2d(c, pred, 64, 4, pred->nb[1], pred->nb[2]);
    Tensor dot = ggml_sum(c, ggml_mul(c, pos, neg));
    Tensor denom = ggml_scale_bias(c, ggml_sum(c, ggml_sqr(c, neg)), 1.f, 1e-8f);
    Tensor base = ggml_mul(c, neg, ggml_div(c, dot, denom));
    Tensor dt = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
    Tensor weight = ggml_dup_tensor(c, dt);
    Tensor velocity = ggml_add(c, base, ggml_mul(c, ggml_sub(c, pos, base), weight));
    Tensor next = ggml_sub(c, x, ggml_mul(c, velocity, dt));
    m.allocate(next);
    set(blank, Floats(2048));
    set(zero, sinusoid(0));
    auto schedule = manifest("flow_schedule.json").at("schedule");
    if (schedule.size() != 6) throw std::runtime_error("Expected six integration steps");
    // Recover the original float32 times from dt and the exact endpoint t=0.
    Floats times(schedule.size()+1);
    for (size_t i = schedule.size(); i-- > 0;)
        times[i] = times[i+1] + schedule[i][0].get<float>();
    bool ok = true;
    const bool diagnostics = std::filesystem::is_directory("checkpoints");
    for (size_t i = 0; i < schedule.size(); ++i) {
        set(time, sinusoid(times[i]));
        set(dt, {schedule[i][0].get<float>()});
        set(weight, {schedule[i][1].get<float>()});
        m.run();
        if (diagnostics) {
            ok &= check("checkpoints/emb" + std::to_string(i+1), emb);
            ok &= check("checkpoints/x" + std::to_string(i+1), next);
        }
        ggml_backend_tensor_copy(next, x);
    }
    ok &= check(root + "flow_ref_out", next);
    printf("flow_patch %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
} catch (const std::exception &e) {
    fprintf(stderr, "flow_patch FAIL: %s\n", e.what());
    return 1;
}
