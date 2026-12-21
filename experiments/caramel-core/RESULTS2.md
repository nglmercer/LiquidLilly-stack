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
