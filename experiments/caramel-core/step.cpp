#include "flow_patch.hpp"
#include "assimilate.hpp"
#include "vocoder.hpp"

struct Caramel {
    static constexpr int capacity = 512;
    Flow flow;
    Model m{"step"};
    Vocoder voc;
    Tensor h, res, cond, context, position, mask, speech, audio, stop_logits, noise;
    Hidden next;
    int32_t pos;

    void cache(const string &name, int depth) {
        // [layer, K/V, head, position, channel] in the captured file.
        Tensor data = m.input("traj/cond_cache_" + name, 128*capacity*2, depth*2);
        auto view = [&](int index) {
            return ggml_view_3d(m.ctx, data, 128, capacity, 2, 128*sizeof(float),
                                128*capacity*sizeof(float), index*data->nb[1]);
        };
        for (int i = 0; i < depth; ++i)
            m.cache[name+"_lm"].push_back({view(2*i), view(2*i+1)});
    }

    Caramel() {
        auto c = m.ctx;
        m.load_weights("assim");
        h = m.input("traj/cond_h", 2048, 1);
        res = m.input("traj/cond_res", 2048, 1);
        cond = m.input("traj/cond_cond", 64, 4);
        context = m.input("traj/cond_context", 1024, 2);
        float start = read_f32(root+"traj/cond_pos.f32", 1)[0];
        if (!(start >= 0 && start < capacity && start == std::floor(start)))
            throw std::runtime_error("Invalid starting position");
        pos = start;
        cache("base", 14);
        cache("residual", 4);
        position = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
        mask = ggml_new_tensor_1d(c, GGML_TYPE_F32, capacity);

        noise = ggml_dup_tensor(c, cond);
        // The production stop decision uses h before assimilation.
        stop_logits = m.linear(ggml_silu(c, m.linear(h, "stop_proj")), "stop_head");
        ggml_build_forward_expand(m.graph, stop_logits);
        Tensor cls = m.weights.at("feat_encoder.special_token");
        Tensor seq = ggml_concat(c, cls, m.linear(cond, "feat_encoder.in_proj"), 1);
        Tensor z = m.stack(seq, "feat_encoder.encoder", 12);
        speech = m.linear(ggml_view_1d(c, z, 1024, 0), "enc_to_lm_proj");
        next = assimilate(m, speech, mask, position);
        ggml_build_forward_expand(m.graph, next.h);
        ggml_build_forward_expand(m.graph, next.res);
        audio = voc.decode(m, cond);
        m.allocate(audio);
        voc.reset();
    }

    bool step(const Floats &bank) {
        if (pos >= capacity) throw std::runtime_error("KV cache full");
        set(noise, bank);
        Tensor x = flow.flow_patch(h, res, cond, noise, context);
        ggml_backend_tensor_copy(x, cond);
        ggml_backend_tensor_set(position, &pos, 0, sizeof(pos));
        Floats causal(capacity, -INFINITY);
        std::fill_n(causal.begin(), pos+1, 0.f);
        set(mask, causal);
        m.run();
        ggml_backend_tensor_copy(next.h, h);
        ggml_backend_tensor_copy(next.res, res);
        voc.advance();
        ++pos;
        auto logits = get(stop_logits);
        if (!std::isfinite(logits[0]) || !std::isfinite(logits[1]))
            throw std::runtime_error("Nonfinite stop logits");
        return logits[1] > logits[0];
    }
};

// Run separately after validation so captured step inputs never feed the trajectory.
static bool replay_flow(Flow &flow, const Floats &banks) {
    auto load = [&](Tensor t, string key) {
        set(t, read_f32(root+"traj/s5_in_"+key+".f32", ggml_nelements(t)));
    };
    load(flow.hidden, "h");
    load(flow.residual, "res");
    load(flow.previous, "cond");
    load(flow.context, "context");
    set(flow.x, Floats(banks.begin()+5*256, banks.begin()+6*256));
    Tensor x = flow.integrate();
    printf("Isolated step 5 flow with captured inputs\n");
    return check(root+"traj/s5_out_cond", x);
}

int main(int argc, char **argv) try {
    bool diagnose = argc == 2 && string(argv[1]) == "--diagnose";
    if (argc != 1 && !diagnose) throw std::runtime_error("Usage: ./step [--diagnose]");
    Caramel model;
    const auto banks = read_f32(root+"traj/voice_noises_10.f32", 10*256);
    auto trajectory = manifest("traj/traj.json").at("traj");
    if (trajectory.size() != 6) throw std::runtime_error("Expected six steps");
    bool ok = true;
    for (int i = 0; i < 6; ++i) {
        printf("Step %d at position %d\n", i, model.pos);
        auto start = banks.begin()+256*i;
        const auto &record = trajectory.at(i);
        if (model.pos != record.at("pos") || ggml_nelements(model.audio) != record.at("n_audio"))
            throw std::runtime_error("Position or audio length mismatch");
        bool stop = model.step(Floats(start, start+256));
        if (stop != record.at("stop")) {
            fprintf(stderr, "Step %d stop mismatch\n", i);
            ok = false;
        }
        string ref = root+"traj/s"+std::to_string(i)+"_out_";
        ok &= check(ref+"cond", model.cond);
        ok &= check(ref+"speech", model.speech);
        ok &= check(ref+"h", model.h);
        ok &= check(ref+"res", model.res);
        ok &= check(ref+"audio", model.audio, 2e-2f);
    }
    if (diagnose) ok &= replay_flow(model.flow, banks);
    printf("step %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
} catch (const std::exception &e) {
    fprintf(stderr, "step FAIL: %s\n", e.what());
    return 1;
}
