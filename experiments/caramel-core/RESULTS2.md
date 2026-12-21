# Caramel streaming step verification

**PASS** on all six steps of “Hi there, how are you?”. The run started from the supplied post-conditioning state at position 70 and used noise banks 0 through 5. Each step consumed the previous ggml outputs, including both KV caches and all vocoder histories. Context stayed fixed. Each step emitted 7,680 samples, for 46,080 samples total. All six stop decisions matched the captured false values.

## Maximum absolute differences from PyTorch

The strict limits are 0.02 for audio and 0.002 for each of h, res, cond and speech. Comparisons cover every element and reject size mismatches and nonfinite differences.

| Step | Position | Audio | h | res | cond | Speech |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 70 | 4.040897e-4 | 7.152557e-7 | 2.127141e-6 | 1.907349e-6 | 1.335144e-5 |
| 1 | 71 | 3.280342e-4 | 4.768372e-7 | 2.861023e-6 | 4.291534e-6 | 5.722046e-6 |
| 2 | 72 | 1.708120e-4 | 4.768372e-7 | 2.026558e-6 | 4.053116e-6 | 5.036592e-6 |
| 3 | 73 | 3.129197e-5 | 7.152557e-7 | 3.814697e-6 | 1.370907e-6 | 3.814697e-6 |
| 4 | 74 | 1.452863e-4 | 9.536743e-7 | 1.877546e-6 | 3.933907e-6 | 6.198883e-6 |
| 5 | 75 | 1.074728e-4 | 9.536743e-7 | 1.115799e-4 | 1.854002e-4 | 5.129576e-4 |

## Final-step sensitivity

The increase first appears in the flow output, before speech encoding or assimilation. Replaying step 5 in ggml with the captured inputs and the same noise bank reduced the patch error from 1.854002e-4 to 8.583069e-6, about 22-fold.

As a separate sensitivity check, the original FP32 PyTorch flow reproduced the step 5 patch exactly. Adding a linear ramp from −1e-6 to +1e-6 across the 256 previous conditioning values changed the output by up to 1.460314e-4. The measured step 4 conditioning error reached 3.933907e-6. These checks support amplification of small recurrent rounding differences. The FSQ output h stayed within 1e-6 throughout.

## Reproduction

Run `make check` in this directory for the standalone flow and assimilation checks and the six-step trajectory. Run `./step --diagnose` to repeat the trajectory and then replay the isolated final flow. Only the optional replay reads captured per-step inputs.

The C++ programs use the prebuilt ggml CPU libraries, four threads and files under `/tmp/caramel-ref`. The encoder uses five bidirectional positions. Both language models write the current row of each 512-position cache and mask all later rows. Only the base language model applies RoPE during assimilation. The vocoder retains convolution inputs and adds each transposed convolution's previous tail before bias. The ggml convolution helpers use FP16 im2col buffers with the supplied FP32 weights.

## GGUF conversion and conditioning verification

The FP32 GGUF measured 4,593,619,136 bytes. The converter reloaded all
444 tensors with gguf-py and checked the inventory, F32 types, shapes,
float64 sums of absolute values and elementwise equality against the
transformed safetensors. All groups passed. Both embedded JSON strings
matched their source files exactly. The model directory contained no
`yield.safetensors`, so the optional head is absent.

An independent comparison matched all 433 weights in the existing C++
fixtures element for element, including the fused rows and vocoder axes.

| Reference manifest | Matched tensors |
|---|---:|
| step_weights_manifest.json | 81 |
| assim_weights_manifest.json | 116 |
| flow_weights_manifest.json | 91 |
| manifest.json (vocoder) | 145 |

The other 11 tensors are the token embedding and ten voice tensors.
See [CONDITIONING.md](CONDITIONING.md) for the naming and layout rules.
The root filesystem had only 3.5 GB free before conversion. I used
`./convert_caramel.py --zstd` to verify the uncompressed file in RAM
and save a compressed copy instead of filling the filesystem.

`./gen_ref_cond.py` reproduced the trajectory's initial position 70
from 61 voice rows and nine tokens. Maximum absolute error was zero for
h, res, cond, context, noise, position and both complete 512-slot caches.
Noise banks 0 through 9 matched exactly. The prefix and unused cache rows
also passed. A fresh `make check` passed flow, assimilation and all six
streaming steps. The C++ tests still read their original fixtures.

The 2,142,199,344-byte archive passed `zstd -t`. For a separate replay,
I decompressed it to memory and initialized the Python conditioning path
using only its config, tokenizer, embeddings, voice banks, LM weights and
fusion projection, with the vocoder disabled. Token IDs, h, res, both
full caches, position, cond and context matched the exported trace exactly.
I also reloaded all 30 trace arrays and checked the initial zeros, mask,
prefixes, fusion concatenation and final-row selections.
