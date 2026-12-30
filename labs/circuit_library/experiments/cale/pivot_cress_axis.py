"""Compute a fixed mean differential using only previous edge activations on CPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save

from experiments.cale import pivot_cress as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check
from experiments.cale.pivot_caraway_single import sha
from experiments.cale.pivot_port_gpu import pack_model


def smooth(z, norm, down, up, rows):
    count = 4
    x = z.reshape(len(z), count, -1)
    x = x * torch.rsqrt(x.square().mean(2, keepdim=True) + 1e-6)
    t = x.flatten(1) * (1 + norm)
    gate = torch.nn.functional.silu((t @ down.T) / count)
    mix = torch.sigmoid(gate @ up.T)
    return (mix * t).view_as(x).mean(1) @ rows.T


def tangent(z, weights):
    src = z.double().requires_grad_(True)
    y = smooth(src, *weights)
    axes = []
    checks = []
    for j in range(y.shape[1]):
        g = torch.autograd.grad(y[:, j].sum(), src, retain_graph=True)[0].mean(0)
        mag = g.norm()
        check(torch.isfinite(mag) and mag > 1e-10, "gradient")
        v = g / mag
        step = 1e-4 * v
        with torch.no_grad():
            plus = smooth(src + step, *weights)[:, j]
            minus = smooth(src - step, *weights)[:, j]
            diff = (plus - minus).mean() / 2e-4
        check(torch.isclose(diff, mag, rtol=2e-6, atol=1e-9), "finite differences")
        axes.append(v.float())
        checks.append([mag.item(), diff.item()])
    return torch.stack(axes), checks


def weights(source):
    index = source / "model.safetensors.index.json"
    check(sha(index) == p.spec()["index"], "checkpoint")
    files = preflight.check_index(preflight.read(index))

    def read(k):
        return pack_model.tensor(
            source, files, preflight.PREFIX + "39." + k + ".weight"
        ).double()

    norm, down, up = [
        read("mlp_hyper_connection." + k)
        for k in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
    ]
    rows = read("mlp.shared_expert.up_proj")[list(p.ROWS)]
    check(
        norm.shape == (8192,)
        and up.shape == (8192, 256)
        and down.shape == (256, 8192)
        and rows.shape == (3, 2048),
        "dimensions",
    )
    return norm, down, up, rows


def extract(source, previous, folder):
    params = weights(source)
    check(
        sha(previous / "up140.safetensors") == p.READER
        and load_file(str(previous / "up140.safetensors"))["up"]
        .double()
        .equal(params[-1][0]),
        "frozen reader",
    )
    report = preflight.read(p.ROOT / "pivot-cassia.json")
    check(report["spec"] == p.old.spec(), "prior results")
    xs = []
    bank = [[] for _ in range(4)]
    for j in range(3):
        key = f"pivot-593/trace-{j}.json"
        check(sha(p.ROOT / key) == report["hashes"][key], "trace")
        t = preflight.read(p.ROOT / key)
        for i in (*range(4), *range(12, 16)):
            f = previous / f"bounds-{j}-{i}.safetensors"
            check(sha(f) == t["rows"][i]["sealed"], "previous state")
            with safe_open(str(f), framework="pt", device="cpu") as data:
                xs.append(data.get_tensor("ref/z"))
                bank[i % 4].append(data.get_tensor("ref/up")[:, 140])
    z = torch.cat(xs)
    bank = torch.stack([torch.cat(row) for row in bank])
    check(z.shape == (1536, 8192) and bank.shape == (4, 384), "coverage")
    axes, checks = tangent(z, params)
    path = folder / "axes.safetensors"
    with path.open("xb") as f:
        f.write(save({"axes": axes, "bank": bank}))
    print(
        json.dumps(
            {
                "sha": sha(path),
                "bytes": path.stat().st_size,
                "checks": checks,
                "gram": (axes.double() @ axes.double().T).tolist(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "previous", "folder"):
        parser.add_argument(k, type=Path)
    extract(**vars(parser.parse_args()))
