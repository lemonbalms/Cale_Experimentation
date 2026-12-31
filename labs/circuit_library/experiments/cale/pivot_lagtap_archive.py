"""A raw little-endian BF16 slice of two depthwise causal filters. Kept private."""

import hashlib
import sys
from pathlib import Path

import torch

from experiments.cale import pack_model, preflight
from experiments.cale.causal_stats import check

LAYERS = (36, 38)
NAME = "kv-lag1.bf16"
SIZE = 2 * 6144 * 2


def coefficients(weight):
    check(
        weight.shape == (8192, 1, 4) and weight.dtype == torch.bfloat16,
        "depthwise BF16",
    )
    return weight[2048:, 0, 2]


def digest(path):
    raw = path.read_bytes()
    check(len(raw) == SIZE and sys.byteorder == "little", "archive format")
    return hashlib.sha256(raw).hexdigest()


def load(path, expected):
    data = path.read_bytes()
    check(
        len(data) == SIZE
        and sys.byteorder == "little"
        and hashlib.sha256(data).hexdigest() == expected,
        "archive identity",
    )
    result = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(2, 6144)
    check(bool(torch.isfinite(result).all()), "finite archive")
    return result


def export(source, path):
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    slices = []
    for i in LAYERS:
        name = preflight.PREFIX + f"{i}.linear_attn.conv1d.weight"
        slices.append(coefficients(pack_model.tensor(source, idx, name)).cpu().clone())
    x = torch.stack(slices)
    check(sys.byteorder == "little" and torch.isfinite(x).all(), "format")
    with path.open("xb") as f:
        f.write(x.view(torch.uint8).numpy().tobytes())
    sha = digest(path)
    check(load(path, sha).equal(x), "archive roundtrip")
    return sha


if __name__ == "__main__":
    print(export(Path(sys.argv[1]), Path(sys.argv[2]) / NAME))
