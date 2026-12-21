#!/home/ubuntu/repos/LiquidLilly-stack/.venv/bin/python
"""Build and check the standalone Caramel F32 GGUF. See CONDITIONING.md for layout."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ubuntu/hymt-bench/llama.cpp/gguf-py")
import gguf
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path("/home/ubuntu/repos/LiquidLilly-stack/models/caramel")
OUT = Path("/tmp/caramel-gguf-out/caramel-f32.gguf")


def tensors(cfg):
    weights = load_file(ROOT / "model.safetensors")
    depths = {
        "base_lm": cfg["backbone"]["num_layers"],
        "residual_lm": cfg["backbone"]["residual_layers"],
        "feat_encoder.encoder": cfg["encoder"]["num_layers"],
        "feat_decoder.estimator.decoder": cfg["flow"]["num_layers"],
    }
    for module, depth in depths.items():
        for i in range(depth):
            prefix = f"{module}.layers.{i}."
            for block, target, parts in (
                ("self_attn", "qkv", ("q", "k", "v")),
                ("mlp", "gate_up", ("gate", "up")),
            ):
                p = prefix + block + "."
                weights[p + target + ".weight"] = torch.cat(
                    [weights.pop(p + part + "_proj.weight") for part in parts], dim=0
                )

    for name, value in sorted(weights.items()):
        # Keep names under GGML_MAX_NAME, including the trailing NUL.
        name = name.replace("feat_decoder.estimator.decoder.", "flow.decoder.")
        yield name.split(".")[0], name, value

    voc = load_file(ROOT / "vocoder.safetensors")
    if len(voc) != 145:
        raise ValueError(f"Expected 145 vocoder tensors, found {len(voc)}")
    for name, value in voc.items():
        if value.ndim == 3:
            value = value.permute(2, 0, 1) if name.endswith("up_w") else value.transpose(1, 2)
        yield "vocoder", "vocoder." + name, value

    for name, value in load_file(ROOT / "voices.safetensors").items():
        # ggml supports four dimensions. Remove only the singleton take axis.
        if value.ndim == 5:
            value = value.squeeze(1)
        yield "voices", "voices." + name, value

    path = ROOT / "yield.safetensors"
    if path.exists():
        for name, value in load_file(path).items():
            yield "yield", "yield." + name, value


def blobs():
    for key in ("config.json", "tokenizer.json"):
        yield "caramel." + key, (ROOT / key).read_bytes().decode("utf-8")


def write(path, cfg):
    w = gguf.GGUFWriter(path, "caramel")
    b = cfg["backbone"]
    w.add_name(cfg["model"])
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_context_length(cfg["max_length"])
    w.add_embedding_length(b["hidden_size"])
    w.add_block_count(b["num_layers"])
    w.add_head_count(b["num_heads"])
    w.add_head_count_kv(b["num_kv_heads"])
    w.add_feed_forward_length(b["intermediate_size"])
    w.add_layer_norm_rms_eps(b["rms_eps"])
    w.add_rope_freq_base(b["rope_theta"])
    w.add_bos_token_id(1)
    w.add_eos_token_id(101)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    for key, blob in blobs():
        w.add_string(key, blob)
    for key in ("sample_rate", "patch_size", "feat_dim"):
        w.add_uint32("caramel." + key, cfg[key])
    w.add_uint32("caramel.residual.block_count", b["residual_layers"])
    for stack in ("encoder", "flow"):
        w.add_uint32(f"caramel.{stack}.block_count", cfg[stack]["num_layers"])
    size = 0
    for _, name, value in tensors(cfg):
        if len(name.encode()) >= 64 or value.ndim > 4:
            raise ValueError(f"Unsupported ggml tensor {name} {value.shape}")
        w.add_tensor(name, value.float().contiguous().numpy())
        size += value.numel() * 4
    if path == OUT:
        available = shutil.disk_usage(path.parent).free
        if path.exists():
            available += path.stat().st_blocks * 512
        if available < size + sum(len(s.encode()) for _, s in blobs()) + 65536:
            raise SystemExit("Insufficient disk for F32 GGUF. Use --zstd for compressed output.")
    try:
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
    finally:
        w.close()


def checksum(x):
    return np.abs(x).sum(dtype=np.float64)


def verify(path, cfg):
    reader = gguf.GGUFReader(path)
    remaining = {t.name: t for t in reader.tensors}
    counts = Counter()
    failures = set()
    for key, blob in blobs():
        field = reader.get_field(key)
        if field is None or field.contents() != blob:
            failures.add("metadata")
        counts["metadata"] += 1

    for group, name, value in tensors(cfg):
        counts[group] += 1
        t = remaining.pop(name, None)
        source = value.float().contiguous().numpy()
        expected = checksum(source)
        if (t is None or t.tensor_type != gguf.GGMLQuantizationType.F32
                or t.data.dtype != np.float32 or t.data.shape != source.shape
                or not np.isfinite(expected) or checksum(t.data) != expected
                or not np.array_equal(t.data, source)):
            print("FAIL", name, "expected F32", source.shape, "sum_abs", expected)
            failures.add(group)
    if remaining or len(reader.tensors) != sum(counts.values()) - counts["metadata"]:
        print("FAIL unexpected or duplicate tensors", list(remaining))
        failures.add("inventory")
    for group, count in counts.items():
        print("FAIL" if group in failures else "PASS", group, count)
    print(f"{path} ({path.stat().st_size:,} bytes), {len(reader.tensors)} tensors")
    for t in reader.tensors:
        print(t.name, t.tensor_type.name, t.data.shape)
    if failures:
        raise SystemExit("Verification failed: " + ", ".join(sorted(failures)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zstd", action="store_true",
                        help="verify in Linux RAM and save only a losslessly compressed .gguf.zst")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = json.loads((ROOT / "config.json").read_bytes())
    if not (ROOT / "yield.safetensors").exists():
        print("yield.safetensors absent, omitting optional yield head")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.zstd:
        with os.fdopen(os.memfd_create(OUT.name), "w+b") as ram:
            path = Path(f"/proc/self/fd/{ram.fileno()}")
            write(path, cfg)
            verify(path, cfg)
            archive = OUT.with_suffix(".gguf.zst")
            with archive.open("wb") as f:
                subprocess.run(["zstd", "-q", "-T2", "-2", "-c"], stdin=ram, stdout=f, check=True)
            subprocess.run(["zstd", "-qt", archive], check=True)
            print("PASS", archive)
    else:
        write(OUT, cfg)
        verify(OUT, cfg)


if __name__ == "__main__":
    main()
