# Caramel FP32 verification

Both ggml CPU binaries passed. Each comparison requires a maximum absolute difference below 0.002 across all values. Size mismatches and nonfinite differences fail verification.

| Supplied PyTorch reference | Values | Max absolute difference | Result |
|---|---:|---:|---|
| flow_ref_out | 256 | 1.19209290e-6 | PASS |
| assim_ref_kcache_l0h0 | 768 | 3.57627869e-7 | PASS |
| assim_ref_h | 2048 | 4.76837158e-7 | PASS |
| assim_ref_res | 2048 | 2.38418579e-6 | PASS |

## Flow diagnostics

The original FP32 PyTorch methods reproduced the supplied final patch exactly. I checked the timestep embeddings first, then the first integration step, then the full trajectory. The patch differences below include accumulated error from previous steps.

| Step | Embedding max absolute difference | Patch max absolute difference |
|---:|---:|---:|
| 1 | 3.05175781e-5 | 2.38418579e-7 |
| 2 | 3.05175781e-5 | 3.27825546e-7 |
| 3 | 3.05175781e-5 | 5.58793545e-7 |
| 4 | 3.05175781e-5 | 5.81145287e-7 |
| 5 | 1.14440918e-5 | 9.53674316e-7 |
| 6 | 3.05175781e-5 | 1.19209290e-6 |

The Python code concatenates two guidance branches along the batch axis. Each branch has 11 positions (2 context, 1 time, 4 conditioning, 4 patch), correcting the brief's count of 17. Biases follow the manifests. The decoder's transformer layers have no bias. Summing the exported time increments backward from zero recovers the six step times.

Assimilation covers a fresh cache at positions 0 through 5. Each layer's contiguous key and value tensors hold all six active rows. Both stacks use an inclusive causal mask. Only the base stack rotates queries and keys. An in-graph CPU operator implements ties-to-even FSQ rounding.

## Reproduce

Run `make check` here to compile and execute both C++ programs with the prebuilt ggml libraries, four CPU threads, the clone's bundled JSON header, and data from `/tmp/caramel-ref`.

The binaries run independently of Python. When the local `checkpoints/` directory exists, flow_patch also verifies all twelve intermediate tensors. To regenerate them and repeat verification, run

```sh
TMPDIR="$PWD" /home/ubuntu/repos/LiquidLilly-stack/.venv/bin/python -B checkpoints.py
make check
```
