"""Optional FP32 diagnostics. Run with the LiquidLilly environment and -B."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/repos/LiquidLilly-stack/liquidlilly")
import caramel

root = Path("/tmp/caramel-ref")
out = Path("checkpoints")
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
caramel.BF = torch.float32
model = caramel.Caramel.__new__(caramel.Caramel)
model.device = "cpu"
model.depth = {model.flow + ".decoder": 12}


def read(name, *shape):
    return torch.from_numpy(np.fromfile(root / name, np.float32)).reshape(*shape)


model.w = {}
for name, entry in json.loads((root / "flow_weights_manifest.json").read_text()).items():
    prefix, suffix = name.rsplit(".", 1)
    suffix = {"w": "weight", "b": "bias"}.get(suffix, suffix)
    model.w[prefix + "." + suffix] = read(entry["file"], *entry["shape"])

model.rope = torch.stack([read(f"rope_{fn}_full.f32", 512, 64) for fn in ("cos", "sin")])
schedule = model.flow_schedule(7)
h, res = [read(f"flow_in_{key}.f32", 1, 1, 2048) for key in ("h", "res")]
prev, x = [read(f"flow_in_{key}.f32", 1, 4, 64) for key in ("previous", "noise")]
delta = read("flow_in_delta.f32", 1, 2, 1024)
for i, step in enumerate(schedule, 1):
    step[0].numpy().tofile(out / f"emb{i}.f32")
    model.schedule = [step]
    x = model.flow_patch(h, res, prev, x, delta)
    x.numpy().tofile(out / f"x{i}.f32")
print("PyTorch replay max abs diff", (x - read("flow_ref_out.f32", 1, 4, 64)).abs().max().item())
