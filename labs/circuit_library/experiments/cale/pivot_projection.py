"""Verify an independent column restore and exact output-norm controls for layer 24."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_subset as subset
from experiments.cale.causal_stats import check

ROOT = subset.ROOT
KEY = preflight.PREFIX + "24.linear_attn.out_proj.weight"
WIDTH = 128
SHAPE = (2048, 4096)


def fingerprint(tensor):
    import torch

    check(tensor.dtype == torch.bfloat16, "BF16 required")
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def controls(block):
    """Rotate adjacent output coordinates by exactly +/- 90 degrees."""
    check(block.ndim == 2 and block.size(0) % 2 == 0, "output pairs")
    plus = block.clone()
    plus[0::2] = -block[1::2]
    plus[1::2] = block[0::2]
    return plus, -plus


def isolate(weight, ids):
    check(
        tuple(weight.shape) == SHAPE
        and len(ids) == len(set(ids))
        and all(type(i) is int and 0 <= i < 32 for i in ids),
        "projection layout",
    )
    return {
        str(i): weight[:, i * WIDTH : (i + 1) * WIDTH].contiguous().clone() for i in ids
    }


def verify(weight, archive):
    import torch

    check(
        tuple(weight.shape) == SHAPE and weight.dtype == torch.bfloat16,
        "output projection",
    )
    check(set(archive) == {str(i) for i in range(32)}, "archive membership")
    metrics = []
    probes = torch.from_numpy(
        np.random.default_rng(280693).standard_normal((WIDTH, 64))
    ).double()
    for i in range(32):
        sl = slice(i * WIDTH, (i + 1) * WIDTH)
        block = archive[str(i)]
        check(
            block.shape == (SHAPE[0], WIDTH)
            and block.dtype == weight.dtype
            and torch.equal(block, weight[:, sl]),
            "external block",
        )
        blank = weight.clone()
        blank[:, sl] = 0
        removed = int(torch.count_nonzero(block))
        check(
            removed > 0 and torch.count_nonzero(blank != weight).item() == removed,
            "column deletion",
        )
        erased = fingerprint(blank)
        blank[:, sl] = block
        check(fingerprint(blank) == fingerprint(weight), "restoration")
        plus, minus = controls(block)
        a, b, c = (v.double() for v in (block, plus, minus))
        check(
            torch.equal(plus, -minus) and torch.equal(controls(minus)[0], block),
            "inverse rotation",
        )
        gram = a.T @ a
        check(
            torch.equal(gram, b.T @ b) and torch.equal(gram, c.T @ c), "Gram identity"
        )
        u, v = a @ probes, b @ probes
        residual = (u * v).sum(0).abs() / (u.square().sum(0))
        check(float(residual.max()) < 1e-12, "orthogonal probe")
        eig = torch.linalg.eigvalsh(gram)
        check(eig.min().item() > 0, "rank")
        metrics.append(
            {
                "head": i,
                "columns": [sl.start, sl.stop],
                "removed_nonzero": removed,
                "block_sha256": fingerprint(block),
                "ablated_sha256": erased,
                "positive_sha256": fingerprint(plus),
                "negative_sha256": fingerprint(minus),
                "frobenius": float(gram.trace().sqrt()),
                "min_gain": float(eig[0].sqrt()),
                "max_gain": float(eig[-1].sqrt()),
                "max_probe_residual": float(residual.max()),
            }
        )
    return metrics


def run(source, packed, dest):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(1)
    screen = preflight.read(ROOT / "pivot-headscan.json")
    selected = subset.selection(screen)["24"]
    check(
        (screen["heads"][0]["layer"], screen["heads"][0]["head"]) == (24, 3),
        "leading head",
    )
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    with safe_open(source / index[KEY], framework="pt", device="cpu") as reader:
        weight = reader.get_tensor(KEY)
    meta = preflight.read(packed / "packed.json")
    check(meta["revision"] == preflight.REVISION, "version")
    common = []
    for name in meta["common"]:
        check(name == Path(name).name, "file")
        with safe_open(packed / name, framework="pt", device="cpu") as reader:
            names = reader.keys()
            if KEY in names:
                common.append(reader.get_tensor(KEY))
    check(
        len(common) == 1 and fingerprint(common[0]) == fingerprint(weight),
        "packed projection",
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = dest / "private-columns.safetensors"
    save_file(isolate(weight, range(32)), path)
    metrics = verify(common[0], load_file(path))
    sizes = {z["head"]: z["match"][2] for z in screen["heads"] if z["layer"] == 24}
    check(
        all(abs(sizes[z["head"]] - z["frobenius"]) < 0.0001 for z in metrics),
        "GPU norm mismatch",
    )
    report = {
        "revision": preflight.REVISION,
        "screen": lab_plan.digest(screen),
        "projection": KEY,
        "shape": SHAPE,
        "sha256": fingerprint(weight),
        "layer24": selected,
        "controls": "All 32 blocks deleted and restored separately from an independent private file. Each signed row rotation preserves the column Gram matrix exactly in CPU float64. No behavioral claim. 64 synthetic probes per head.",
        "heads": metrics,
    }
    (dest / "projection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["sha256"], len(metrics), metrics[3]["frobenius"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
