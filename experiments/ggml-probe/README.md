# ggml feasibility probe: Caramel vocoder op chain

Compiles against ggml and verifies the complete vocoder op chain —
causal conv1d with manual left padding, snake activation
(x + sin^2(ax)/a) and conv_transpose1d upsampling — against a naive
reference implementation.

Measured result (2026-12-21, Xeon CPU backend, ggml from llama.cpp):

    conv1d+snake stage: max abs diff = 0.000327
    full chain:         max abs diff = 0.000166  (f16 im2col precision)
    PROBE PASS

Findings that matter for an implementation:

- CORRECTION (superseded by experiments/caramel-vocoder): ggml conv1d
  computes exactly PyTorch correlation semantics, NO kernel flip. This
  probe's own reference implemented true convolution, and the flip
  compensated the error. See the caramel-vocoder README, which is
  verified against real weights.
- ggml conv pads symmetrically; causal streaming requires manual left
  padding (ggml_pad_ext) exactly like the reference Python manages
  history explicitly - the streaming history buffer design carries over
  directly.
- im2col internally computes in f16, so expect ~3e-4 absolute numeric
  noise on fp32 weights. Acceptable for audio, irrelevant vs int8/model
  quantization noise.
- conv_transpose1d output length is (T-1)*stride + K in both ggml and
  PyTorch - identical semantics, overlap-add tail handling ports 1:1.

Build:

    cmake -B build -DGGML_VULKAN=OFF -DGGML_CUDA=OFF ...
    cmake --build build --target ggml
    g++ -O2 -fopenmp -o probe caramel_vocoder_probe.cpp \
        -I<llama.cpp>/ggml/include -L<build>/ggml/src \
        -lggml -lggml-cpu -lggml-base -lpthread -lm
