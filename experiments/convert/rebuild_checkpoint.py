"""Reassemble an HF-style LFM3-Audio checkpoint from LiquidLilly's INT8 packed
weights, keeping the adapter-merged language model. Output feeds llama.cpp's
convert_hf_to_gguf.py."""
import sys
import json
import shutil
import numpy as np
from pathlib import Path
from safetensors.torch import load_file
from safetensors.numpy import save_file
import torch

SRC = "/home/ubuntu/repos/LiquidLilly-stack/models/hearing/model-int8.safetensors"
HEARING = Path("/home/ubuntu/repos/LiquidLilly-stack/models/hearing")
OUT = Path("/tmp/lilly-gguf/ckpt")
OUT.mkdir(parents=True, exist_ok=True)
GROUP = 64

print("loading packed checkpoint...")
data = {k: v for k, v in load_file(SRC).items()}

out = {}
skip_prefixes = ("audio_encoder.", "audio_projector.")
n_deq = n_copy = 0
keys = sorted(data.keys())
done = set()
for k in keys:
    if k in done:
        continue
    if k.startswith(skip_prefixes):
        continue
    if not k.startswith("language_model."):
        continue
    if k.endswith(".packed"):
        base = k[: -len(".packed")]
        scale_k = base + ".scale"
        packed = data[k].float().numpy()
        scale = data[scale_k].float().numpy()
        rows, width = packed.shape
        w = packed.reshape(rows, width // GROUP, GROUP) * scale.reshape(rows, width // GROUP, 1)
        w = w.reshape(rows, width).astype(np.float16)
        newk = "lfm.model." + base[len("language_model."):] + ".weight"
        out[newk] = w
        done.add(scale_k)
        n_deq += 1
    elif k.endswith(".scale"):
        continue
    elif k.endswith(".weight"):
        w = data[k]
        w = w.to(torch.float16).numpy()
        newk = "lfm.model." + k[len("language_model."):]
        out[newk] = np.ascontiguousarray(w)
        n_copy += 1

print(f"dequantized {n_deq} int8 projections, copied {n_copy} plain weights, total {len(out)} tensors")
missing_scale = [k for k in keys if k.endswith('.scale') and k not in done and k.startswith('language_model.')]
print("orphan scales:", len(missing_scale))

save_file(out, str(OUT / "model.safetensors"))
print("weights written")

# config: stock multimodal config as-is (converter picks the lfm section itself)
shutil.copy(HEARING / "config.json", OUT / "config.json")
# tokenizer files
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
    src = HEARING / f
    if src.exists():
        shutil.copy(src, OUT / f)
        print("copied", f)
print("checkpoint dir ready at", OUT)
