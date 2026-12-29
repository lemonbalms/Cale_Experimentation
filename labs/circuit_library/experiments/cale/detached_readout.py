"""Small standalone A-D readout for one frozen Qwen4 revision, not a language model."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

MODEL = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HASHES = {
    "hc_norm.weight": "f90b5e282032249564d8cc3da9da4636336facef7b6503bb6a834c7c8293bbf4",
    "input_mix_weight_down.weight": "f44ff7b7a0e7790ec4c6faa4db0dc2e823b09f3aa3247e46e5e7a2b8a7e34392",
    "input_mix_weight_up.weight": "0a9cb5d8e85a890f9b17913ea251b03308cc68ae30d624745686face0887b949",
    "letters": "15fcea844d37a24e290bd016721a61c894ae79bd624ae41af11b4fa44330841d",
}
SIZES = ((8192,), (256, 8192), (8192, 256), (4, 2048))
ORDER = ("base", "via", "carry", "rcarry", "direct", "rdirect", "write", "rwrite")


def digest(x):
    return hashlib.sha256(
        x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def verify(weights):
    if set(weights) != set(HASHES):
        raise ValueError("keys")
    for k, shape in zip(HASHES, SIZES, strict=True):
        w = weights[k]
        if (
            tuple(w.shape) != shape
            or w.dtype != torch.bfloat16
            or digest(w) != HASHES[k]
        ):
            raise ValueError(k)


def export(source, dest):
    idx = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = {}
    for k in HASHES:
        name = (
            "lm_head.weight"
            if k == "letters"
            else "model.language_model.hyper_connection_mixer." + k
        )
        if Path(idx[name]).name != idx[name]:
            raise ValueError("weight path")
        with safe_open(source / idx[name], framework="pt", device="cpu") as f:
            weights[k] = (
                f.get_slice(name)[32:36].clone()
                if k == "letters"
                else f.get_tensor(name)
            )
    verify(weights)
    dest.mkdir(exist_ok=False)
    save_file(
        weights,
        str(dest / "readout.safetensors"),
        metadata={"revision": MODEL, "letters": "ABCD"},
    )
    verify(load_file(dest / "readout.safetensors"))
    shutil.copyfile(__file__, dest / "readout.py")
    for doc in ("LICENSE", "NOTICE"):
        if (source / doc).is_file():
            shutil.copyfile(source / doc, dest / doc)
    meta = {
        "model": MODEL,
        "keys": HASHES,
        "parameters": sum(w.numel() for w in weights.values()),
        "bytes": (dest / "readout.safetensors").stat().st_size,
        "input": "[8,8192] BF16 post-L39, final prompt token",
        "output": "[8,4] A B C D logits",
        "sha256": hashlib.sha256(
            (dest / "readout.safetensors").read_bytes()
        ).hexdigest(),
    }
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


class Readout:
    def __init__(self, folder, device):
        weights = load_file(Path(folder) / "readout.safetensors")
        verify(weights)
        self.scale, self.down, self.up, self.letters = [
            weights[k].to(device) for k in HASHES
        ]

    @torch.inference_mode()
    def __call__(self, x):
        if (
            x.dtype != torch.bfloat16
            or x.shape != (8, 8192)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected 8 finite BF16 states of width 8192")
        a = x.to(self.scale.device).reshape(8, 1, 4, 2048).float()
        a = a * torch.rsqrt((a * a).mean(-1, keepdim=True) + 1e-6)
        n = (a.flatten(-2) * (self.scale.float() + 1)).bfloat16()
        low = F.silu(F.linear(n, self.down) * 0.25)
        mixes = F.linear(low, self.up).sigmoid()
        out = (n * mixes).reshape(8, 1, 4, 2048).mean(2)
        return F.linear(out, self.letters).squeeze(1).float()


def replay(decoder, source):
    cases = 0
    files = []
    for i in range(3):
        states = load_file(source / f"state-{i}.safetensors")["h"]
        if states.shape != (32, 8, 8, 8192):
            raise ValueError("bad shape")
        # Compute all scores before opening any reference labels or logits.
        preds = torch.stack(
            [torch.stack([decoder(x) for x in batch]) for batch in states]
        ).cpu()
        data = json.loads((source / f"part-{i}.json").read_text())
        for b, ids, h, ref in zip(
            preds,
            [a["ids"] for a in data["diagnostics"]],
            states,
            data["diagnostics"],
            strict=True,
        ):
            if digest(h) != ref["state"]:
                raise ValueError("state")
            for k, y in zip(ORDER, b, strict=True):
                expected = [data["scores"][k][rid] for rid in ids]
                if y.tolist() != expected:
                    raise ValueError(f"score mismatch {i} {k}")
                cases += len(y)
        files.append({"shard": i, "input": digest(states), "scores": digest(preds)})
    return {"trial": source.name, "vectors": cases, "files": files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("export", "replay"))
    ap.add_argument("package", type=Path)
    ap.add_argument("source", nargs="+", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.action == "export":
        if len(args.source) != 1:
            ap.error("one checkpoint required")
        export(args.source[0], args.package)
    else:
        torch.cuda.set_per_process_memory_fraction(0.05)
        readout = Readout(args.package, "cuda")
        print(json.dumps([replay(readout, src) for src in args.source], indent=2))
