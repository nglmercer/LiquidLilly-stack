#!/home/ubuntu/repos/LiquidLilly-stack/.venv/bin/python
"""Trace the real CPU VoiceStream initialization and compare with the step fixture."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
STACK = Path("/home/ubuntu/repos/LiquidLilly-stack")
sys.path.insert(0, str(STACK))
import numpy as np
import torch
import liquidlilly.caramel as car

OUT = Path(__file__).resolve().parent / "conditioning"
TRAJ = Path("/tmp/caramel-ref/traj")
PROFILE = "caramel-2-female"
TEXT = "Hi there, how are you?"
TONE = "normal"
SEED = 697


class Trace(car.Caramel):
    def snap(self, name, tensor):
        a = tensor.detach().cpu().numpy()
        dtype = "<i4" if a.dtype.kind in "iu" else "<f4"
        a = np.ascontiguousarray(a, dtype=dtype)
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite {name}")
        filename = name + "." + dtype[1:]
        a.tofile(OUT / filename)
        self.files[name] = dict(file=filename, shape=list(a.shape), dtype=dtype)

    def state(self, prefix):
        for key in ("h", "res", "cond", "context", "noise", "pos", "speech"):
            self.snap(prefix + key, getattr(self, key))
        for key, cache in self.cache.items():
            self.snap(prefix + "cache_" + key.removesuffix("_lm"), cache)

    def start(self):
        super().start()
        self.files = {}
        self.state("pre_")

    def tokens(self, text, tone):
        self.ids = super().tokens(text, tone)
        self.snap("token_ids", torch.tensor(self.ids))
        return self.ids

    def stack(self, x, name, pos=None, count=None, reference=None):
        if name == self.base:
            self.positions = pos.tolist()
            self.end = count
            self.snap("positions", pos)
            self.snap("mask", (self.index[:count] <= pos[:, None]).int())
            self.snap("rope", self.rope.index_select(1, pos))
            self.snap("embeddings", x)
            for key, cache in self.cache.items():
                self.snap("prefix_" + key, cache[..., :self.offset, :])
        else:
            self.snap("residual_input", x)
        result = super().stack(x, name, pos, count, reference)
        self.snap(name + "_output", result)
        return result

    def linear(self, x, name):
        if name == "fusion_concat_proj":
            self.snap("fusion_input", x)
        return super().linear(x, name)


def check(engine, voice):
    for key in ("h", "res", "cond", "context", "noise", "pos", "cache_base", "cache_residual"):
        spec = engine.files["cond_" + key]
        actual = np.fromfile(OUT / spec["file"], dtype=spec["dtype"])
        expected = np.fromfile(TRAJ / f"cond_{key}.f32", dtype="<f4")
        if actual.shape != expected.shape:
            raise ValueError(f"Size mismatch for {key}")
        error = np.max(np.abs(actual - expected))
        print(f"{key} max_abs={error:.9g}")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
    bank = np.fromfile(TRAJ / "voice_noises_10.f32", dtype="<f4")
    np.testing.assert_array_equal(voice.noises[:10].numpy().ravel(), bank)
    for key, letter in ((engine.base, "b"), (engine.residual, "r")):
        for i, suffix in enumerate("kv"):
            cache = engine.cache[key][:, i]
            src = engine.voices[f"{PROFILE}.{letter}{suffix}"]
            torch.testing.assert_close(cache[..., :engine.offset, :], src.float(), rtol=0, atol=0)
            if cache[..., engine.end:, :].count_nonzero():
                raise ValueError(f"Unexpected cache write after {engine.end}")
    if (engine.positions != list(range(engine.offset, engine.end))
            or engine.end != engine.offset + len(engine.ids)
            or engine.end != voice.position or engine.end != engine.pos.item()):
        raise ValueError("Inconsistent positions")
    print("PASS trajectory state, noise banks 0–9, cache prefixes, tails and positions")


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    car.BF = torch.float32
    engine = Trace(STACK / "models/caramel", steps=7, graph=False, device="cpu")
    engine.offset = engine.voices[PROFILE + ".bk"].size(3)
    voice = car.VoiceStream(engine, TEXT, TONE, seed=SEED)
    engine.state("cond_")
    engine.snap("voice_noises", voice.noises)
    info = dict(text=TEXT, tone=TONE, seed=SEED, profile=PROFILE, capacity=engine.capacity,
                offset=engine.offset, prompt_end=engine.offset, end=engine.end,
                previous=0, history=0, reuse_prompt=False, pos=voice.position,
                token_ids=engine.ids, positions=engine.positions, files=engine.files)
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print("ids", engine.ids, "positions", engine.positions, "next", voice.position)
    check(engine, voice)


if __name__ == "__main__":
    main()
