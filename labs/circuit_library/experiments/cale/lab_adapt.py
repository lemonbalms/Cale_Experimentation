"""Register activation-derived specialists, precision map, route and transfer controls."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cale import (
    cross_masks,
    full,
    pack_model,
    preflight,
    protocol,
)
from experiments.cale import lab_plan as plan

ADAPTER = "harness-hub/Qwen4-35B-A3B-opencode-adapted"
REV = "2061455faf2a0d76ee08075506418a3b074d443a"
FILES = {
    "adapter_config.json": "3e189e648261bbbc10beaf49ab8ebd7929da41f4af405554015d9e9be43ae388",
    "adapter_model.safetensors": "7c52d8b7a4213495c8c8ab5239a4ca825eea22f9c6ced63d5a3787de930a6e50",
}
EXTRA = ["mixed_table", "int8_table", "route_table", "adapted_packed"]


def top(score, eligible, n):
    if (
        not np.isfinite(score).all()
        or (score < 0).any()
        or eligible.shape != score.shape
        or eligible.dtype != bool
    ):
        raise ValueError("invalid channel map")
    indices = np.flatnonzero(eligible)
    if not 0 <= n <= len(indices):
        raise ValueError("wrong budget")
    rng = np.random.default_rng(2081)
    rng.shuffle(indices)
    keep = np.zeros_like(eligible)
    keep.flat[indices[np.argsort(-score.ravel()[indices], kind="stable")[:n]]] = True
    return keep


def specialist(energy, parent, core):
    if (core & ~parent).any() or not np.any(energy[parent & ~core] > 0):
        raise ValueError("missing extension evidence")
    return core | top(
        energy, parent & ~core, round(parent.sum() * 0.85) - int(core.sum())
    )


def make_maps(base, energy):
    parent, core = base["packed"], base["core"]
    scores = np.maximum.reduce([energy[g] for g in plan.DOMAINS])
    out = {g: specialist(energy[g], parent, core) for g in plan.DOMAINS[3:]}
    out["high"] = np.stack(
        [top(x, m, round(m.sum() * 0.25)) for x, m in zip(scores, parent, strict=True)]
    )
    for j, g in enumerate(plan.DOMAINS):
        src = out[g] if g in out else base[g]
        if np.any(core & ~src):
            raise ValueError("source missing shared channels")
        out["random-" + g] = core | plan.scramble(src & ~core, parent & ~core, 340 + j)
    return out


def routing(rows):
    train = {
        g: [
            plan.features(r["question"])
            for r in rows
            if r["panel"] == "practice" and r["group"] == g
        ]
        for g in plan.DOMAINS
    }
    return {
        r["id"]: plan.classify(r["question"], train)
        for r in rows
        if r["panel"] != "practice"
    }


def adapter_files(path):
    if any(pack_model.digest(path / n) != sha for n, sha in FILES.items()):
        raise ValueError("wrong recipient")
    config = preflight.read(path / "adapter_config.json")
    if (
        config["base_model_name_or_path"] != preflight.MODEL
        or config["r"] != 32
        or config["lora_alpha"] != 64
        or config["use_dora"]
        or config["use_rslora"]
    ):
        raise ValueError("unexpected adapter layout")
    return config


def prepare(root):
    if (root / "adaptive.json").exists():
        verify(root)
        return
    data = plan.check(root)
    adapter_files(root / "recipient-adapter")
    masks = plan.masks(root)
    with np.load(root / "energy.npz", allow_pickle=False) as energy:
        generated = make_maps(masks, energy)
    for k, v in generated.items():
        (root / (k + ".bits")).write_bytes(cross_masks.packed(v))
    versions = {k: pack_model.digest(root / (k + ".bits")) for k in generated}
    contract = {
        "main": plan.digest(preflight.read(root / "plan.json")),
        "recipient": [ADAPTER, REV, FILES],
        "energy": pack_model.digest(root / "energy.npz"),
        "artifacts": versions,
        "routes": routing(data),
        "conditions": plan.RULES["adaptive"] + EXTRA,
        "policy": "Unfiltered route evaluated before fallback. If specialist loses more than 1 on its 20 dev items, use packed. Apply fallback unchanged to the portable model.",
        "release": "Compare paired accuracy with packed. Require one-sided 95% lower bound above -2 pp for a noninferiority claim. Export as experimental regardless of outcome.",
        "portable": "top quarter BF16 plus INT8 residual and INT8 lookup. Fresh process, all test items.",
    }
    full.dump(root / "adaptive.json", contract)
    print("registered", plan.digest(contract))


def verify(root):
    c = preflight.read(root / "adaptive.json")
    if (
        c["main"] != plan.digest(preflight.read(root / "plan.json"))
        or c["conditions"] != plan.RULES["adaptive"] + EXTRA
        or c["recipient"] != [ADAPTER, REV, FILES]
    ):
        raise ValueError("different study")
    masks = plan.masks(root)
    for k, expected in c["artifacts"].items():
        path = root / (k + ".bits")
        if pack_model.digest(path) != expected:
            raise ValueError("mask changed")
        masks[k] = cross_masks.unpack(path.read_bytes(), protocol.SHAPE)
    return c, masks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
