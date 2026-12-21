# Implementing LiquidLilly-class full duplex voice in llama.cpp/ggml

Status: feasibility verified experimentally, 2026-12-21. Every claim
below is backed either by in-tree shipping code (linked) or by a probe
run in this repository (experiments/ggml-probe, experiments/convert,
experiments/duplex).

## Verdict first

A complete implementation is feasible with existing ggml ops and
infrastructure; nothing requires inventing new kernels. The work is
integration, not research. A temporary half-duplex solution exists
TODAY with zero new code (turn-based realtime server, already measured
at 0.17 s latency / 2-2.6x realtime on a Tesla T4 over Vulkan, ~1x on
8 CPU cores). The full duplex experience is a phased engineering
project estimated at 2-4 weeks for someone comfortable in the llama.cpp
codebase, decomposed below. It merits upstream PRs, in the order given
in the last section.

## What already exists in llama.cpp master (verified in tree)

| piece | where | status |
|---|---|---|
| LFM3-Audio backbone inference (encoder, depthformer, codec decoder, maskgit sampling) | tools/mtmd/models/lfm3a-gen.cpp, mtmd-helper-gen.cpp (lfm3a_gen_audio_pipeline) | shipping, measured working |
| Realtime websocket server (PCM16 in/out, input_audio_buffer append/commit) | tools/server/server-realtime.cpp | shipping, measured working |
| Full-duplex response plumbing in the server (duplex mode: no commit turn, response runs until cancel) | server-realtime.cpp lines 186-193, 416-424 | shipping, but gated on the moshi pipeline only |
| Full duplex generation reference (input audio interleaved with output while generating) | mtmd moshi pipeline, MTMD_GEN_AUDIO_TYPE_MOSHI | shipping for Hibiki/Moshi |
| HiFi-GAN snake vocoder pattern identical to Caramel's vocoder (snake activation x + sin^2(ax)/a, dilated causal conv resblocks, conv_transpose1d upsampling) | tools/mtmd/models/chatterbox-gen.cpp lines 435-503 | shipping for Chatterbox TTS |
| Vulkan kernels for every vocoder op (conv_transpose_1d f32 pipeline, im2col pipelines, all elementwise ops) | ggml/src/ggml-vulkan/ggml-vulkan.cpp | shipping |
| Adapter-merged LiquidLilly weights running in llama.cpp | this repo, experiments/convert | verified: 3/3 conversational responses in LiquidLilly's style where stock echoes input |

## The four gaps, with implementation design for each

### 1. Full duplex generation loop for LFM3A (the core work)

Today lfm3a_gen_audio_pipeline is turn-based: the caller's audio is
tokenized into the prompt, generation runs to completion, then the next
turn opens. LiquidLilly's experience requires the moshi-style loop:
while generating output frames, newly arrived input audio keeps being
encoded and injected frame-synchronously.

Design: extend lfm3a_gen_audio_pipeline with the interleave pattern
from the moshi pipeline (mtmd-helper-gen.cpp). The depthformer already
consumes interleaved audio/text streams by design - the LFM3-Audio
architecture was built for this. The server side is already plumbed:
caps.audio_duplex currently requires MOSHI; admitting LFM3A is a one
line change once the pipeline supports it, plus handling
input_audio_buffer.append during an open response (the duplex branch
in server-realtime.cpp already implements the websocket protocol side).

Effort: the largest single piece, roughly 1-2 weeks including careful
KV cache/position management for the interleave.

### 2. Dual channel input (echo cancellation by construction)

LiquidLilly feeds TWO channels into the hearing encoder: the caller
mic and the agent's own speaker return (conversation.py line 360:
np.stack((caller, pair[1]))). Knowing its own output signal is what
lets the model not interrupt itself - no separate echo canceller.

Design: extend the realtime protocol with a second input channel
(input_audio_buffer may carry interleaved stereo, or a parallel buffer
for the reference channel), and extend the lfm3a input preprocessing
to consume both. The hearing encoder itself is channel-agnostic at the
ggml level - the mixing happens in the interface conditioning, which is
part of the adapter weights already converted.

Effort: days. Protocol design is the main decision.

### 3. Caramel-2 vocoder port (voice quality upgrade)

UPDATE 2026-12-21: the vocoder half is now VERIFIED working in pure
ggml with the real weights - see experiments/caramel-vocoder. Max diff
6.6e-5 vs the PyTorch reference on stock ggml, 1.6e-7 with f32 im2col.
All conversion questions are answered (direct weight copies, causal
padding via ggml_pad_ext, dilation correct in dense+depthwise paths).
Every component is now validated with working ggml implementations
(experiments/caramel-core, experiments/caramel-vocoder):

| piece | validation | max diff |
|---|---|---|
| vocoder (full decode chain) | real weights, offline decode | 6.6e-5 stock ggml |
| encoder transformer stack | 12-layer bidirectional pass | 3.3e-6 |
| flow_patch (6-step CFG integration, timestep embeddings) | full trajectory | 1.2e-6 |
| assimilate (causal KV-cache base 14L + residual 4L, FSQ, fusion) | incl. deep KV cache check | 4.8e-7 |
| yield head (causal transformer encoder classifier) | real yield.safetensors | 1.5e-3 |
| step() machine (full composition, streaming vocoder, KV continuation) | 6-step real generation trajectory end-to-end, 30/30 checks | audio 4e-4, hidden states ~1e-6 |

The step() composition is now validated end-to-end in
experiments/caramel-core/step.cpp: starting from the post-conditioning
state at position 70, it reproduces six generation steps of real speech
("Hi there, how are you?") with max audio diff 4.0e-4 (limit 0.02) and
hidden-state diffs ~1e-6 - recurrent rounding amplification at the last
step was analyzed and confirmed benign (FSQ output h stays within 1e-6
throughout). Implementation detail: divided into vocoder.hpp /
flow_patch.hpp / assimilate.hpp, all streaming state (convolution
histories, transposed-conv overlap tails, KV caches) verified persistent
across chunks. See RESULTS2.md for the per-step table and sensitivity
analysis.

What remains is packaging, not numerics: the tokenizer, voice-reference
cache management (voices.safetensors), and the conversion script.

Note first: speech output already works through the codec decoder in
the stock mmproj. Caramel is the QUALITY upgrade (flow-matching
patches + 48 kHz snake vocoder), not a blocker.

Op inventory from the reference (liquidlilly/caramel.py), each checked
against ggml:

| component | ops | ggml support |
|---|---|---|
| base_lm / residual_lm / encoder / flow estimator transformers | rms_norm, fused qkv attention with GQA (16/2 heads, dim 128), RoPE, SiLU gate MLP, KV cache | all standard llama-family ops, shipping everywhere |
| flow matching loop | timestep embedding + Euler integration over the estimator (5-16 steps) | ggml_timestep_embedding exists (Vulkan pipeline confirmed); the loop is host code |
| vocoder | causal conv1d streaming, conv_transpose1d upsample, snake activation, tanh | VERIFIED numerically in experiments/ggml-probe (max diff 1.7e-4); the same architecture ships in chatterbox-gen.cpp |
| voice adapter | rank-64 merge into attention/mlp projections (merge_voice) | host-side weight math at load time, no runtime ops |

The conversion script needs to read models/caramel/*.safetensors and
write them into the mmproj GGUF (or a separate GGUF) with the kernel
flip documented in the probe README.

Status update: the conversion script now exists and is verified -
experiments/caramel-core/convert_caramel.py produces caramel-f32.gguf
(444 tensors, 4.6 GB FP32) embedding the full tokenizer.json and
config.json, with every tensor verified elementwise against the fused
safetensors layout and cross-checked against all 433 weights the
validated C++ fixtures consume. gen_ref_cond.py reproduces the
conditioning phase exactly (max error zero across token ids, both full
KV caches, and all state) and a replay initializing purely from the
GGUF contents matched the reference trace exactly. Layout and naming
rules are documented in CONDITIONING.md.

Remaining for upstream: port the validated step machine into
tools/mtmd/models/ following the chatterbox precedent, reading weights
from this GGUF. That is pure integration work inside llama.cpp's
framework - every numerical question is closed.

### 4. Yield head (turn-taking policy)

A 4-layer transformer encoder (width 1024, causal over at most 37
frames) over concatenated hidden states, trained to predict caller
onsets. Ops: linear, LayerNorm, GELU, causal self-attention. All
trivially in ggml. It consumes intermediate hidden states, so the
integration point is the generation pipeline exposing hidden states
per frame.

Effort: days once gap 1 exists. Can ship after the rest.

## Phased plan

Phase 0 (done, zero code): turn-based voice conversation on Vulkan/CPU
with stock model; adapter-merged conversion verified in this repo.

Phase 1: Caramel vocoder port as a standalone mtmd gen module. Can be
validated independently against reference audio, does not depend on
the duplex loop. Highest standalone value: better voice for ALL
lfm3a audio output, not just duplex use.

Phase 2: full duplex interleave for lfm3a + enabling the server duplex
branch. Depends only on understanding the moshi pipeline deeply.

Phase 3: dual channel input protocol + preprocessing.

Phase 4: yield head integration.

Phases 1 and 2 are independent and can proceed in parallel or in either
order.

## Does it merit upstream PRs?

Yes, with sequencing per the repository rules (one logical change per
PR, prior issue discussion for large changes):

1. First PR candidate: Caramel vocoder (phase 1). Self-contained,
   independently testable, benefits every lfm3a user, follows the
   chatterbox-gen.cpp precedent exactly. This is the strongest first
   contribution.
2. The duplex interleave (phase 2) needs prior issue discussion - it
   extends a generation pipeline and the realtime protocol. The
   tracking issue already exists with measured evidence.
3. Phases 3-4 are follow-ups, each small.

Not suitable for upstreaming: nothing in this plan. Everything is
generic LFM3-Audio support, not LiquidLilly-specific hacks. The
LiquidLilly-specific artifacts (persona prompt, backchannel banks,
dialogue tuning) live in the weights, which already convert cleanly.

## Honest risks

- The interleave position/KV management (phase 2) is where subtle bugs
  will live. Mitigation: the moshi pipeline is a working reference for
  exactly this pattern in the same file.
- Caramel voice quality at ggml f16 im2col precision vs reference bf16:
  probe noise is 1.7e-4 on fp32 weights; audibly irrelevant, but final
  validation must be listening tests against reference audio.
- Flow steps tradeoff: reference quality at 12-16 steps vs speed at
  5-8 steps. On the T4 measured in the original stack, even 5 steps
  at fp16 gave 4.8x realtime synthesis - ggml should do better, but
  this must be re-measured, not assumed.
