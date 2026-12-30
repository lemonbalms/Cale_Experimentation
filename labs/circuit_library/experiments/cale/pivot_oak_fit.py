"""Build a frozen C-row intervention exclusively from the archived 449 states."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_oak as p
from experiments.cale import pivot_oak_capture as capture
from experiments.cale.causal_stats import check


def digest(x):
    return hashlib.sha256(
        x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def solve(x, d):
    matrix = (x.T @ x) / len(x)
    matrix.diagonal().add_(p.RIDGE * matrix.diagonal().mean())
    z = torch.linalg.solve(matrix, d)
    return z / (d @ z), matrix


def fit(row, direction, clean, drop):
    x = row.double()
    d = direction.double() / direction.double().norm()
    target = -(x @ d)
    u, _ = solve(clean, d)
    v, metric = solve(torch.cat((clean, drop)), d)
    delta = target * v
    # Least-cost perpendicular control with constraints on both d and delta.
    basis = torch.stack([d, v / v.norm()], 1)
    reference = torch.linalg.qr(basis).Q
    seed = torch.roll(d, 113)
    solution = torch.linalg.solve(metric, torch.cat([seed[:, None], reference], 1))
    null = solution[:, 0]
    proj = solution[:, 1:]
    null = null - proj @ torch.linalg.solve(reference.T @ proj, reference.T @ null)
    null = null * (delta.norm() / null.norm())
    steps = torch.stack([target * d, target * u, delta, delta / 2, -delta, null, -null])
    check(torch.isfinite(steps).all() and abs(float(target)) > 1e-8, "fit")
    rows = (x + steps).to(row.dtype)
    real = rows.double() - x
    undo = (x - rows.double()).float()
    check(
        torch.equal((rows.float() + undo).to(row.dtype), row.expand_as(rows)),
        "lossless edit",
    )
    stats = {
        "archive": list(capture.ARCHIVE),
        "row": digest(row),
        "direction": digest(direction),
        "components": [digest(q) for q in undo],
        "edited": [digest(q) for q in rows],
        "inputs": [digest(q) for q in (clean, drop)],
        "counts": [len(clean), len(drop)],
        "projection": float(-target),
        "gram": (real @ real.T).tolist(),
        "ideal": steps.norm(dim=1).tolist(),
        "along": (real @ d).tolist(),
        "error": (real - steps).norm(dim=1).tolist(),
        "calibration_mae": [(c @ real.T).abs().mean(0).tolist() for c in (clean, drop)],
    }
    return rows, undo, stats


def calibrate(folder):
    blocks = []
    fixed = {}
    for j, old in enumerate(capture.ARCHIVE):
        with safe_open(
            folder / f"oak-{j}.safetensors", framework="pt", device="cpu"
        ) as f:
            check(f.metadata()["archive"] == old, "prior data")
            for k in ("row", "direction"):
                z = f.get_tensor(k)
                check(
                    z.shape == (2048,) and fixed.setdefault(k, z).equal(z),
                    "frozen tensors",
                )
            s = f.get_tensor("state")
            check(
                s.shape == (24, 4, 64, 2048) and torch.isfinite(s).all(),
                "calibration shape",
            )
            blocks.append(s[:, :2])
    clean, drop = torch.cat(blocks).transpose(0, 1).reshape(2, -1, 2048).double()
    rows, undo, stats = fit(fixed["row"], fixed["direction"], clean, drop)
    for name, data in (("intervention", rows), ("component", undo)):
        path = folder / (name + ".safetensors")
        check(not path.exists(), "new artifact")
        save_file({name: data}, path)
    with (folder / "calibration.json").open("x") as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("calibrated", stats["counts"], stats["row"], digest(undo))


def read(folder):
    info = json.loads((folder / "calibration.json").read_bytes())
    rows = load_file(folder / "intervention.safetensors")["intervention"]
    undo = load_file(folder / "component.safetensors")["component"]
    check(
        info["archive"] == list(capture.ARCHIVE)
        and info["counts"] == [4608, 4608]
        and rows.dtype == torch.bfloat16
        and undo.dtype == torch.float32
        and rows.shape == undo.shape == (len(p.EDITS), 2048)
        and [digest(r) for r in rows] == info["edited"]
        and [digest(q) for q in undo] == info["components"],
        "component files",
    )
    return rows, undo, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    path = parser.parse_args().folder
    calibrate(path)
    read(path)
