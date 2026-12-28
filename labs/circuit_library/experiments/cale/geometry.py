"""Follow-up masks. Match the activation baseline's budget in every expert."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from experiments.cale import full, preflight, protocol

CUTS = (50, 55, 60, 65, 70, 75)
PRIMARY = 65
SEEDS = (101, 202, 303)
RIDGE = 1e-5
STUDY = "geometry-50-75"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def novelty(columns, scores):
    """Ridge residual squared after projection on earlier normalized columns."""
    import torch

    if columns.ndim != 3 or scores.shape != columns.shape[::2]:
        raise ValueError("expected expert, hidden, channel dimensions")
    order = scores.argsort(dim=-1, descending=True, stable=True)
    unit = torch.nn.functional.normalize(columns.float(), dim=1, eps=1e-12)
    unit = unit.gather(2, order.unsqueeze(1).expand_as(unit))
    gram = unit.transpose(1, 2) @ unit
    gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
    lower = torch.linalg.cholesky(gram)
    residual = lower.diagonal(dim1=-2, dim2=-1).square().sub(RIDGE).clamp(0, 1)
    return torch.empty_like(residual).scatter(1, order, residual)


def ranks(values):
    order = np.argsort(-values, axis=-1, kind="stable")
    rank = np.empty(order.shape, np.int32)
    np.put_along_axis(rank, order, np.arange(order.shape[-1]), axis=-1)
    return rank


def masks(scores, residual, cuts=CUTS):
    if (
        scores.shape != residual.shape
        or scores.ndim != 3
        or not np.isfinite(scores).all()
        or not np.isfinite(residual).all()
        or scores.min() < 0
        or residual.min() < 0
        or residual.max() > 1
    ):
        raise ValueError("bad activation or geometry")
    if np.count_nonzero(scores) < round(scores.size * (100 - min(cuts)) / 100):
        raise ValueError("insufficient observed channels")
    # Use the first study's exact permutation for ties on the global boundary.
    perm = np.random.default_rng(protocol.SEED).permutation(scores.size)
    order = perm[np.argsort(-scores.ravel()[perm], kind="stable")]
    ranked = {"geometry": ranks(scores * residual)}
    for seed in SEEDS:
        ranked[f"random-{seed}"] = ranks(
            np.random.default_rng(seed).random(scores.shape)
        )
    for cut in cuts:
        k = round(scores.size * (100 - cut) / 100)
        base = np.zeros(scores.size, dtype=bool)
        base[order[:k]] = True
        base = base.reshape(scores.shape)
        yield cut, "activation", base
        counts = base.sum(axis=-1, keepdims=True)
        for name, rank in ranked.items():
            yield cut, name, rank < counts


def collect(root, out):
    import torch
    from safetensors import safe_open

    model = root / "models/Qwen4-35B-A3B" / preflight.REVISION
    prior = root / "results/full-1000"
    if preflight.read(prior / "run.json")["source"] != full.fingerprint():
        raise ValueError("different first study")
    if preflight.read(prior / "complete.json")["evaluations"] != 1000:
        raise ValueError("incomplete first study")
    mapping = preflight.check_index(
        preflight.read(model / "model.safetensors.index.json")
    )
    scores = np.load(prior / "t5.npy", allow_pickle=False)
    if scores.shape != protocol.SHAPE or scores.dtype != np.float32:
        raise ValueError("bad shape or dtype")
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 8 * 2**30:
        raise RuntimeError("need a single free compute device with 8 GiB headroom")
    torch.cuda.set_per_process_memory_fraction(0.075)
    torch.set_float32_matmul_precision("highest")
    leftover = np.empty_like(scores)
    start = time.monotonic()
    with torch.inference_mode():
        for layer in range(len(scores)):
            name = preflight.expert_key(layer, "down_proj")
            with safe_open(
                str(model / mapping[name]), framework="pt", device="cpu"
            ) as f:
                w = f.get_slice(name)
                if w.get_dtype() != "BF16" or w.get_shape() != [256, 2048, 512]:
                    raise ValueError("bad down projection")
                for i in range(0, 256, 32):
                    sl = slice(i, i + 32)
                    columns = w[sl].to("cuda")
                    z = torch.as_tensor(scores[layer, sl], device="cuda")
                    leftover[layer, sl] = novelty(columns, z).cpu().numpy()
            if layer % 5 == 4:
                print(
                    "layer",
                    layer + 1,
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    if not np.isfinite(leftover).all():
        raise ValueError("nonfinite residuals")
    np.save(out / "residual.npy", leftover)
    return {
        "seconds": time.monotonic() - start,
        "peak_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def mask_path(out, cut, method):
    return out / "masks" / f"{cut}-{method}.npy"


def build(root, out, verify=False):
    prior = root / "results/full-1000"
    scores = np.load(prior / "t5.npy", allow_pickle=False)
    residual = np.load(out / "residual.npy", allow_pickle=False)
    if not verify:
        (out / "masks").mkdir(exist_ok=True)
    stats = {}
    for cut, method, keep in masks(scores, residual):
        if method == "activation":
            reference = keep
            if cut in protocol.CUTS:
                with np.load(
                    prior / "t5" / f"prune-{cut}.npz", allow_pickle=False
                ) as raw:
                    if not np.array_equal(keep, raw["keep"]):
                        raise ValueError("first-study endpoint mismatch")
        counts = keep.sum(axis=2)
        if not np.array_equal(reference.sum(axis=2), counts):
            raise ValueError("unmatched expert")
        path = mask_path(out, cut, method)
        if not verify:
            np.save(path, keep)
        disk = np.load(path, allow_pickle=False)
        if disk.dtype != bool or not np.array_equal(disk, keep):
            raise ValueError("corrupt mask")
        stats[f"{cut}-{method}"] = {
            "hash": digest(path),
            "kept": int(keep.sum()),
            "changed": int((keep & ~reference).sum()),
            "live_experts": int(np.count_nonzero(counts)),
            "mean_residual": float(residual[keep].mean(dtype=np.float64)),
            "score_mass": float(
                scores[keep].sum(dtype=np.float64) / scores.sum(dtype=np.float64)
            ),
        }
    return {
        "masks": stats,
        "scores": digest(prior / "t5.npy"),
        "residual": digest(out / "residual.npy"),
        "ridge": RIDGE,
    }


def main():
    root = Path.cwd()
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = root / "results" / STUDY
    if not args.verify:
        out.mkdir(exist_ok=True)
        if (out / "masks.json").exists():
            raise RuntimeError("masks already frozen")
        full.dump(out / "timing.json", collect(root, out))
        full.dump(out / "masks.json", build(root, out))
    manifest = preflight.read(out / "masks.json")
    if manifest != build(root, out, verify=True):
        raise ValueError("mask replay differs")
    for cut in CUTS:
        m = manifest["masks"][f"{cut}-geometry"]
        print(cut, m["changed"], "/", m["kept"], "replacements")
    print("PASS 30 matched masks", preflight.read(out / "timing.json"))


if __name__ == "__main__":
    main()
