"""Per-row symmetric INT8 storage. Kernels still compute in BF16."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


def q8(rows):
    x = rows.float()
    scale = x.abs().amax(dim=-1, keepdim=True) / 127
    scale.masked_fill_(scale == 0, 1)
    return (x / scale).round().clamp_(-127, 127).to(torch.int8), scale


def restore(q, s):
    return (q.float() * s).bfloat16()


class Table(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        rows, cols = json.loads((path / "lookup.json").read_text())["shape"]

        def raw(name, dt, n):
            src = path / name
            if src.stat().st_size != n * dt.itemsize:
                raise ValueError("truncated embedding")
            return torch.from_file(str(src), shared=False, size=n, dtype=dt)

        self.weight = raw("lookup.i8", torch.int8, rows * cols).view(rows, cols)
        self.scale = raw("lookup.f32", torch.float32, rows).view(rows, 1)

    def forward(self, ids):
        return restore(self.weight[ids], self.scale[ids])


def table(source, target):
    target.mkdir(exist_ok=True, parents=True)
    x = load_file(source / "lookup.safetensors")["table"]
    if (target / "lookup.json").exists():
        if list(Table(target).weight.shape) != list(x.shape):
            raise ValueError("wrong shape")
        return check_table(target, x)
    t = time.monotonic()
    with (
        (target / "lookup.i8.partial").open("wb") as a,
        (target / "lookup.f32.partial").open("wb") as b,
    ):
        for i, batch in enumerate(x.split(131072)):
            v, s = q8(batch)
            if not torch.isfinite(s).all():
                raise ValueError("bad embedding")
            v.numpy().tofile(a)
            s.numpy().tofile(b)
            if i % 200 == 0:
                print(i, "chunks", round(time.monotonic() - t, 1), flush=True)
    for n in ["lookup.i8", "lookup.f32"]:
        (target / (n + ".partial")).replace(target / n)
    (target / "lookup.json").write_text(json.dumps({"shape": list(x.shape)}))
    check_table(target, x)


def sample_ids(count, n=4096):
    if count <= 0 or n <= 1:
        raise ValueError("invalid sample size")
    return torch.arange(n, dtype=torch.int64) * (count - 1) // (n - 1)


def check_table(target, x):
    m = Table(target)
    sample = sample_ids(len(x))
    y = m(sample)
    if not torch.equal(y, restore(*q8(x[sample]))):
        raise ValueError("lookup mismatch")
    print(
        "PASS INT8 lookup",
        x.shape,
        float((y - x[sample]).float().norm() / x[sample].float().norm()),
    )


def encode(bundle, high):
    if high.dtype != torch.bool or high.shape != bundle["index"].shape:
        raise ValueError("invalid precision map")
    out = {"index": bundle["index"], "high": high}
    for name in ("gate", "up", "down"):
        x = bundle[name]
        out[name + "_bf"] = x[high].contiguous()
        pairs = [q8(chunk) for chunk in x[~high].split(4096)]
        q, s = (torch.cat(y) for y in zip(*pairs, strict=True))
        out[name + "_q"] = q
        out[name + "_scale"] = s
    return out


def decode(data):
    high = data["high"]
    out = {"index": data["index"]}
    for name in ("gate", "up", "down"):
        a = data[name + "_bf"]
        x = a.new_empty(len(high), a.shape[1])
        x[high] = a
        x[~high] = restore(data[name + "_q"], data[name + "_scale"])
        out[name] = x
    return out


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    table(args.source, args.target)
