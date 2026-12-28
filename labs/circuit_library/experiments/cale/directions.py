"""Measure output-weight geometry only, without generating tokens or pruning."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.cale.preflight import REVISION, expert_key, read


def measure(columns):
    """Compare all unordered pairs, ignoring the sign only for overlap ranking."""
    matrix = np.asarray(columns, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        raise ValueError("expected a finite matrix with at least two columns")
    norms = np.linalg.norm(matrix, axis=0)
    if (norms == 0).any():
        raise ValueError("a zero column has no direction")
    unit = matrix / norms
    i, j = np.triu_indices(unit.shape[1], 1)
    cosine = (unit.T @ unit)[i, j].clip(-1, 1)
    order = np.argsort(np.abs(cosine), kind="stable")
    angles = np.degrees(np.arccos(cosine))

    def pair(index):
        return {
            "channels": [int(i[index]), int(j[index])],
            "angle_deg": float(angles[index]),
            "squared_projection": float(cosine[index] ** 2),
        }

    return {
        "pairs": len(order),
        "within_5_deg_of_orthogonal": int((abs(angles - 90) <= 5).sum()),
        "upper_median_overlap": pair(order[len(order) // 2]),
        "max_overlap": pair(order[-1]),
    }


def first_expert(raw):
    """Decode one little-endian BF16 slice, keeping all 2,048 output dimensions."""
    bits = np.frombuffer(raw, dtype="<u2").reshape(2048, 512)
    columns = (bits.astype("<u4") << 16).view("<f4")
    return {
        "revision": REVISION,
        "tensor": expert_key(0, "down_proj"),
        "expert": 0,
        "slice_sha256": hashlib.sha256(raw).hexdigest(),
        **measure(columns),
    }


def from_checkpoint(root):
    import torch
    from safetensors import safe_open

    path = root / "models" / "Qwen4-35B-A3B" / REVISION
    key = expert_key(0, "down_proj")
    shard = read(path / "model.safetensors.index.json")["weight_map"][key]
    if Path(shard).name != shard:
        raise ValueError("invalid shard name")
    with safe_open(str(path / shard), framework="pt", device="cpu") as model:
        tensor = model.get_slice(key)
        if tensor.get_dtype() != "BF16" or tensor.get_shape() != [256, 2048, 512]:
            raise ValueError("unexpected expert layout")
        raw = tensor[0].contiguous().view(torch.uint8)
        return first_expert(raw.numpy().tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(from_checkpoint(args.root), indent=2))
