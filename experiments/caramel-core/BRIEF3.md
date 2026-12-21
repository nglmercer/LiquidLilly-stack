# BRIEF3: Caramel GGUF conversion script + conditioning wiring

You are extending the verified Caramel ggml port in this directory. Read RESULTS2.md and step.cpp first for what exists. Everything below is PYTHON work except where noted. The reference implementation is /home/ubuntu/repos/LiquidLilly-stack/liquidlilly/caramel.py — read it fully before writing anything. Do NOT modify anything outside this directory.

## Deliverable 1: convert_caramel.py

A Python script (python3, use the venv at /home/ubuntu/repos/LiquidLilly-stack/.venv/bin/python which has torch/safetensors; gguf writing must use the gguf package from /home/ubuntu/hymt-bench/llama.cpp/gguf-py — add its path with sys.path.insert) that:

1. Reads /home/ubuntu/repos/LiquidLilly-stack/models/caramel/model.safetensors + vocoder.safetensors + voices.safetensors + config.json + tokenizer.json
2. Writes /tmp/caramel-gguf-out/caramel-f32.gguf containing ALL weights needed by the verified step machine:
   - feat_encoder transformer stack (12 layers, the fused qkv/gate_up layout exactly as load_weights in caramel.py fuses them — replicate that fusion), in_proj, enc_to_lm_proj, special_token, stop_proj/stop_head
   - base_lm 14 layers + residual_lm 4 layers (assimilate stack, fused layout)
   - flow estimator weights (fsq + estimator + in/out/cond/time projections)
   - vocoder 145 tensors in the exact raw torch layout our caramel_voc/step.cpp code consumes
   - yield head weights from /home/ubuntu/repos/LiquidLilly-stack/models/caramel/yield.safetensors if present (check; if absent note it)
   - voice conditioning banks from voices.safetensors
   - the tokenizer.json embedded as a GGUF metadata string blob
   - config.json embedded as metadata
3. Follows the conventions of /home/ubuntu/hymt-bench/llama.cpp/conversion/chatterbox.py for metadata style (read it first), but this is a STANDALONE script — do not integrate into llama.cpp's conversion framework, just mirror its gguf-writing idioms.
4. Weight tensor names in the GGUF must follow a documented scheme: print the full tensor list at the end. Use the caramel.py dotted names verbatim where possible.
5. VERIFY: write a verify step in the script that re-reads the produced GGUF with the gguf package and checks every tensor shape+dtype and a checksum (sum of abs values, float64) against the source safetensors values. PASS/FAIL printout per group.

## Deliverable 2: conditioning reference generation + documentation

1. Read caramel.py VoiceStream.__init__/engine.condition carefully. Document in CONDITIONING.md the exact conditioning pipeline: tokenizer usage, voice bank layout (bk/sk keys, offsets), what positions the caches get pre-filled to, what previous/reuse_prompt do.
2. Write gen_ref_cond.py that runs the conditioning phase for ("Hi there, how are you?", "normal", seed=697) exactly as /tmp/caramel-ref/gen_ref_traj.py did, but exports the FULL intermediate chain: token ids, the pre-conditioning inputs (h/res/cond/context before cache fill), and the post-conditioning state — plus enough metadata (positions, offsets) that a C++ implementation could reproduce conditioning from just the GGUF + tokenizer.
3. Estimate honestly in CONDITIONING.md: what fraction of conditioning is already covered by verified ggml pieces (encoder stack, assimilate cache-fill mode) vs what glue is new.

## Rules
- Verify everything you write by running it. Numbers must be real.
- Update RESULTS2.md with a new section on conversion verification.
- Files live in this directory. Do not touch /home/ubuntu/hymt-bench/llama.cpp or LiquidLilly-stack repos.
