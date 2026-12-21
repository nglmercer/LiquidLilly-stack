# LFM3-Audio-2B in llama.cpp: Vulkan/CPU verification

Evidence that the base architecture underneath LiquidLilly already runs
speech-to-speech in llama.cpp, realtime, on both Vulkan and CPU. Measured
2026-12-21 on a Tesla T4 (sm_75, driver 580.196.07) and an 8-core Xeon
Platinum 8259CL, llama.cpp build b13578 (prebuilt Ubuntu binaries).

## Measured

Input: 3.8 s of English speech (VCTK), streamed as PCM16 16 kHz mono to
`/v1/realtime`, response requested with `output_modalities: ["text", "audio"]`.

| backend | flags | end-of-input to first audio | generation speed | total memory |
|---|---|---:|---:|---:|
| Vulkan (Tesla T4) | `-ngl 99 -fa 1` | ~0.2-1.0 s | **~2x realtime** | ~1.3 GB |
| CPU (8-core Xeon) | `-ngl 0 -t 8` | ~0.6-1.4 s | **~1.03x realtime** | ~1.3 GB |

The first Vulkan run includes one-time shader compilation (~5 s extra);
the numbers above are warm runs. Model: `LFM3-Audio-2B-Q4_K_M.gguf` (1.1 GB)
plus `mmproj-LFM3-Audio-2B-Q4_K_M.gguf` (172 MB), both from
[LiquidAI/LFM3-Audio-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF).

## Reproduce

```bash
# 1. llama.cpp b13578 or newer (Vulkan build for GPU, plain build for CPU)
# 2. download the two GGUF files linked above into this directory
# 3. server, Vulkan:
llama-server -m LFM3-Audio-2B-Q4_K_M.gguf \
  --mmproj mmproj-LFM3-Audio-2B-Q4_K_M.gguf -ngl 99 -fa 1 --port 8399
#    or CPU:
llama-server -m LFM3-Audio-2B-Q4_K_M.gguf \
  --mmproj mmproj-LFM3-Audio-2B-Q4_K_M.gguf -ngl 0 -t 8 --port 8400
# 4. input audio, PCM16 16 kHz mono:
ffmpeg -i your-speech.wav -ar 16000 -ac 1 -f s16le input16k.pcm
# 5. benchmark:
pip install websockets
python3 rtbench.py 8399 input16k.pcm
```

## What this means for LiquidLilly

The gap between this base model and LiquidLilly's tuned full-duplex
behavior is four specific pieces, not a whole new runtime:

1. the rank-64 dialogue adapter (possibly already merged into the
   published INT8 checkpoint — unverified)
2. the Caramel-2 flow-matching vocoder replacing the codec decoder
3. the dual-channel echo-aware input (mic + own playback every 80 ms)
4. the yield/interruption classifier head

Note on behavior: the base LFM3-Audio checkpoint often echoes or
transcribes the input instead of holding a real dialogue. That tuning
is exactly what LiquidLilly adds on top.
