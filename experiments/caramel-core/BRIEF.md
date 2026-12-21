# Task: implement Caramel flow_patch + assimilate in pure ggml/C++, bit-validated

You are implementing two core pieces of the Caramel-2 speech model in
C++ against the ggml library, validated numerically against PyTorch
references with real weights. All the risky numeric questions are
already answered in verified reference implementations - your job is
mechanical scale-out plus careful orchestration.

## Layout of the world

- Reference data: `/tmp/caramel-ref/` - raw little-endian f32 files + JSON manifests
- Validated reference implementations (READ THESE FIRST, follow their exact idioms):
  - `/home/ubuntu/repos/LiquidLilly-stack/experiments/caramel-vocoder/caramel_voc.cpp` - full vocoder verified at 6.6e-5 max diff
  - `/home/ubuntu/repos/LiquidLilly-stack/experiments/caramel-vocoder/caramel_stack.cpp` - full transformer stack verified at 3.3e-6
  - `/home/ubuntu/repos/LiquidLilly-stack/experiments/caramel-vocoder/README.md` - conversion facts
- PyTorch reference source: `/home/ubuntu/repos/LiquidLilly-stack/liquidlilly/caramel.py` (read-only, do not modify anything in this repo)
- ggml build: `/tmp/ggmlbuild/ggml/src/libggml*.a` with headers at `/home/ubuntu/hymt-bench/llama.cpp/ggml/include` (read-only, do not modify the clone)
- Your workdir: `/home/ubuntu/repos/caramel-ggml` - put everything here

## Critical ggml facts (verified, trust these)

- `ggml_mul_mat(a, b)` computes a^T . b: out[i,j] = a_col_i . b_col_j, result [a->ne1, b->ne1]
- Linear layers: torch weight [out, in] must be TRANSPOSED into ggml [in, out] (element (k,o) = torch[o*in+k])
- ggml_conv_1d / ggml_conv_1d_dw compute exactly PyTorch conv1d correlation. Weights copy DIRECTLY, no kernel flip, no permutation. Causal padding: manual ggml_pad_ext of (K-1)*dilation on the left
- ggml tensors are column-major-ish: ne0 fastest. Attention activations as [features, seq]
- Build big graphs: ggml_new_graph_custom with a large node count (40000+)
- Allocate AFTER building the whole graph: create weight tensors, build graph, ggml_backend_alloc_ctx_tensors, then fill weights via ggml_backend_tensor_set, then ggml_backend_graph_compute
- ggml_rms_norm(x, eps) exists; ggml_silu, ggml_soft_max (over ne0), ggml_concat(ctx,a,b,dim), ggml_tanh, ggml_sin, ggml_view_2d/3d for slicing, ggml_cont to materialize views

## Deliverable 1: flow_patch in ggml (`flow_patch.cpp`)

Replicate `Caramel.flow_patch` from caramel.py exactly:

Inputs (files in /tmp/caramel-ref): flow_in_h [1,1,2048], flow_in_res [1,1,2048],
flow_in_previous [1,4,64], flow_in_noise [1,4,64], flow_in_delta [1,2,1024].
Target: flow_ref_out [1,4,64]. Weights: flow_weights_manifest.json (91 tensors,
filenames floww_*). Rope tables: rope_cos_full / rope_sin_full [512, 64] rows=positions.

The algorithm (read caramel.py flow_patch + flow_schedule + embed for exact details):
1. mu = cat(linear(h, lm_to_dit_proj), linear(res, res_to_dit_proj), seqdim) -> [1,2,1024],
   add delta, then cat along BATCH dim with zeros -> [2,4,1024] (CFG pos/neg pairs)
2. cond = linear(previous, cond_proj) [1,4,1024] -> repeat to batch 2
3. x = noise; for each of 6 schedule steps (flow_schedule.json has dt/weight per step):
   - timestep embedding emb: sinusoidal embed of the step time through time_mlp
     (linear_1, silu, linear_2) PLUS delta_time_mlp of embed(0) - read flow_schedule()
     in caramel.py for the exact formula: 1000*t*exp(arange(512)*(-ln(10000)/511)),
     concat sin/cos halves -> [1,1,1024]; the dt/weight values are precomputed in the json
   - seq = cat along seq dim: mu [2,4,1024], emb broadcast [2,1,1024], cond [2,8,1024],
     linear(x, in_proj) repeated to batch 2 [2,4,1024] -> seq len 17
   - out = transformer stack (feat_decoder.estimator.decoder, 12 layers, width 1024,
     SAME architecture as the validated caramel_stack.cpp: fused qkv 16+2+2 heads dim 128,
     rope with position 0..16, BIDIRECTIONAL attention/no mask, rmsnorm, swiglu,
     but NOTE: this stack's linears have BIASES - check the manifest)
   - take last 4 positions, out_proj -> [2,4,64], split pos/neg by batch
   - scale = sum(pos*neg) / sum(neg^2); base = neg*scale; x = x - dt*(base + (pos-base)*weight)
4. compare final x against flow_ref_out

## Deliverable 2: assimilate in ggml (`assimilate.cpp`)

Replicate `Caramel.assimilate` for the case positions=0..5, count=6 (fresh cache):

Input: assim_in_speech [1,6,2048]. Targets: assim_ref_h [1,1,2048], assim_ref_res [1,1,2048],
deep check assim_ref_kcache_l0h0 [6,128] (base layer 0, kv-index 0=k, head 0, positions 0..5).
Weights: assim_weights_manifest.json (116 tensors, filenames assimw_*).

1. h = stack(speech, base_lm, positions, count) in CACHE mode - read stack() in caramel.py:
   causal mask cache_pos <= pos, kv cache write at positions, rope applied per position.
   base_lm: 14 layers width 2048, heads 16+(2+2) dim 128, inter 3072. NO biases.
   Note the mask: position j attends cache rows 0..pos[j] inclusive.
2. h = linear((linear(h, fsq_layer.in_proj).tanh()*9).round()/9, fsq_layer.out_proj)
   - the FSQ quantization is part of the graph: tanh, scale 9, round, scale 1/9
3. assimilated h = last position only -> compare assim_ref_h
4. r = linear(cat((h_all_positions, speech), feature dim), fusion_concat_proj) [2048->2048, note input is 4096]
5. res = stack(r, residual_lm, positions, count)[:, -1:] - residual_lm: 4 layers, same width,
   but NO ROPE (positions still used for the causal mask). compare assim_ref_res

## Verification bar

Run both binaries. PASS criteria: max abs diff < 2e-3 against every reference file
(they were computed in fp32; expect ~1e-5 if everything is right, the validated
examples hit 3e-6 to 7e-6). Print clear PASS/FAIL lines.

## Constraints

- Do not modify anything outside /home/ubuntu/repos/caramel-ggml
- Do not modify or rebuild the ggml clone; just link the prebuilt static libs
- Compile with: g++ -O2 -fopenmp -I/home/ubuntu/hymt-bench/llama.cpp/ggml/include -L/tmp/ggmlbuild/ggml/src -lggml -lggml-cpu -lggml-base -lpthread -lm
- Work incrementally: validate the timestep embedding first, then one integration step, then the full loop. Print intermediate diffs.
- When both pass, write a summary in RESULTS.md with the measured diffs
