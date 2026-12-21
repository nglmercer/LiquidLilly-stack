# Adapter-carrying GGUF conversion: verified working

Converts LiquidLilly's INT8 packed checkpoint (which has the rank-64
dialogue adapter merged into the language projections) into a standard
GGUF that llama.cpp can serve with the stock LFM3-Audio mmproj. This
closes the largest of the four migration gaps in
`experiments/duplex/MIGRATION.md`: the conversational tuning now
travels with the model.

## Measured behavior difference (2026-12-21, Tesla T4, Vulkan, b13578)

Same input (3.8 s VCTK speech), same server flags, `q8_0` conversion:

| model | behavior over repeated runs |
|---|---|
| stock LFM3-Audio-2B Q4_K_M | often echoes or transcribes the input verbatim; occasionally answers |
| **adapter-merged conversion (this)** | **3/3 runs answer conversationally in LiquidLilly's signature third-person analytic style** ("The person who felt that everything said about asylum seekers was negative is the narrator.") |

Latency and speed unchanged: 0.17-0.18 s end-of-input to first audio
(warm), 2.1-2.6x realtime generation, Vulkan. First run after server
start pays shader compilation (~16 s observed once).

## How

`rebuild_checkpoint.py`:

1. Reads `models/hearing/model-int8.safetensors` (142 grouped INT8
   projections with per-64-weight FP32 scales + 144 plain tensors)
2. Dequantizes to fp16, remaps `language_model.*` keys to the stock
   HF layout `lfm.model.*` the llama.cpp converter expects
3. Writes a standard checkpoint dir (config, tokenizer, weights)

Then the stock upstream conversion:

```bash
python3 rebuild_checkpoint.py   # writes /tmp/lilly-gguf/ckpt
PYTHONPATH=gguf-py python3 convert_hf_to_gguf.py /tmp/lilly-gguf/ckpt \
    --outfile lilly-lfm3-q8_0.gguf --outtype q8_0
llama-server -m lilly-lfm3-q8_0.gguf \
    --mmproj mmproj-LFM3-Audio-2B-Q4_K_M.gguf -ngl 99 -fa 1 --port 8401
```

The mmproj (audio encoder, projector, codec decoder, depthformer) is
the unmodified stock one: the adapter only touches language model
projections.

## Honest caveats

- Double quantization: the weights went fp16 -> INT8 (LiquidLilly) ->
  fp16 (dequantized) -> Q8_0. The effective precision is INT8-grade;
  going lower (Q4) would degrade further and was not tested.
- The conversion carries the *weights* of the adapter. Whether the full
  turn-taking feel of the reference stack transfers is a behavioral
  question - the yield classifier and dual-channel input are still
  absent here, so this is not yet the complete LiquidLilly experience.
- Run-to-run variance exists: one run hallucinated a book title. That
  is ordinary LM behavior, not a conversion artifact.
