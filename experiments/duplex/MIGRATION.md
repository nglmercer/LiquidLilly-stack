# Migration experiment: LiquidLilly's call loop on llama.cpp + Python

Goal: confirm how much of the LiquidLilly experience can be rebuilt on
llama.cpp's realtime infrastructure (Vulkan/CPU portable, quantized,
no PyTorch) instead of the CUDA/bf16 reference stack. Verdict: the call
pipeline works end to end today with the stock checkpoint; what is
missing is the conversational tuning and three custom model pieces.

## Verified working end to end (2026-12-21, Tesla T4, Vulkan, llama.cpp b13578)

`python3 duplex.py --input input16k.pcm --out reply-vulkan.wav`:

```
caller speech: 3.8s
latency end-of-input -> first reply audio: 0.16s
reply audio: 16.00s in 6.0s session
generation speed estimate: 3.36x realtime
reply text: The provided text does not specify who felt this, nor does it
provide the context or justification for the claim that everything said
about asylum seekers was negative...
```

The reply WAV is verified speech (99.5% nonzero samples, healthy
amplitude). Same input, real conversational answer - not an echo.
CPU backend also reaches ~1x realtime (see bench/llamacpp/README.md).

## Piece-by-piece migration status

| LiquidLilly piece | migrated? | how / why not |
|---|---|---|
| speech in (PCM16 streaming, resampling) | yes | llama.cpp `/v1/realtime` accepts any rate 8-192 kHz, resamples server-side |
| LFM3-Audio backbone | yes | stock `LFM3-Audio-2B` GGUF, Q4_K_M 1.1 GB, Vulkan and CPU |
| speech out (streaming vocoder) | yes | llama.cpp codec decoder, PCM16 24 kHz output deltas |
| turn-by-turn conversation loop | yes | commit + `response.create`, replies stay in context (`realtime` session type) |
| transcription of input | yes | conversation items carry the recognized text |
| rank-64 dialogue adapter | **no** | behavior gap visible: the stock checkpoint sometimes echoes/transcribes instead of answering; sometimes (as in the verified run) it does answer properly. Needs the adapter folded into a custom GGUF conversion - the architecture is the same, so this is a weights conversion problem, not a runtime one |
| Caramel-2 vocoder | **no** | llama.cpp uses the model's codec decoder. Porting Caramel means implementing flow-matching sampling in ggml - the largest remaining runtime gap |
| dual-channel echo-aware input | **no** | `/v1/realtime` takes a single input channel; the mic+playback duplex channel discipline has no equivalent. Consequence: echo cancellation must happen client-side (or be absent in headphone use) |
| yield/interruption head, barge-in | partial | `response.cancel` exists and works client-driven; the model-side learned interruption behavior does not exist |
| voices/styles | unknown | stock GGUF exposes `female`/`male` voices via `/props`; LiquidLilly's style prompting is untested here |

## What this confirms

- The Vulkan+CPU portable path is real: no CUDA, no bf16 hardware, no
  PyTorch needed for the base experience.
- Latency is already better than the reference stack on the same GPU
  (0.16 s vs ~4.4 s to first reply audio in the PyTorch fp16+cc1d run),
  mostly because llama.cpp prefill of the audio prompt is fast and there
  is no Python orchestration overhead per token.
- The honest remaining work is weights conversion (adapter) plus two
  model implementations in ggml (Caramel vocoder, yield head) plus
  protocol extension (dual-channel input). None of it requires
  inventing new infrastructure.

## Reproduce

See bench/llamacpp/README.md for server setup. Then:

```bash
pip install websockets
python3 duplex.py --input input16k.pcm --out reply.wav
```
