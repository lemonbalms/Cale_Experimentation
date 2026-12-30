"""Freeze two scalar controls using only the old, unedited 585 inputs."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from experiments.cale import pivot_caraway as p
from experiments.cale import pivot_chervil_check as c
from experiments.cale.causal_stats import check


def fit(x, labels):
    yes, no = int(labels.sum()), int((~labels).sum())
    check(
        yes * no > 0 and len(x) == yes + no and torch.isfinite(x).all(),
        "balanced controls",
    )
    order = x.argsort()
    vals = x[order].tolist()
    labels = labels[order].tolist()
    best = None
    positives = 0
    for i in range(1, len(x)):
        positives += int(labels[i - 1])
        if vals[i - 1] == vals[i]:
            continue
        threshold = (vals[i - 1] + vals[i]) / 2
        gap = vals[i] - vals[i - 1]
        negatives = i - positives
        for sign, hits in [
            (1, (yes - positives) * no + negatives * yes),
            (-1, positives * no + (no - negatives) * yes),
        ]:
            rank = hits, gap, -threshold, sign
            if best is None or rank > best:
                best = rank
    check(best is not None, "variable input")
    return {
        "threshold": -best[2],
        "sign": best[3],
        "balanced": best[0] / (2 * yes * no),
    }


def train(source, folder):
    w, _ = c.reader.read(folder / "reader-0.safetensors", p.READER)
    rows = []
    labels = []
    prior = c.load(p.ROOT / "pivot-chervil.json")
    check(prior["reader"]["sha"] == p.READER, "reader")
    for job in range(3):
        name = f"pivot-585/trace-{job}.json"
        check(c.digest(p.ROOT / name) == prior["hashes"][name], "prior")
        trace = c.load(p.ROOT / name)
        for i, rec in enumerate(trace["rows"]):
            path = source / f"bounds-{job}-{i}.safetensors"
            check(c.digest(path) == rec["sealed"], "sealed")
            with safe_open(str(path), framework="pt", device="cpu") as f:
                rows.append(f.get_tensor("ref/x").double() @ w.double().T)
                labels.append(f.get_tensor("tokens")[:, 5 * (i % 2)] == 33)
    y = torch.cat(labels)
    check(len(y) == 3072 and int(y.sum()) == 1152, "prior coverage")
    x = torch.cat(rows)
    controls = [fit(col, y) for col in x.T]
    dest = folder / "controls.json"
    with dest.open("x") as file:
        print(
            json.dumps(
                {"reader": p.READER, "source": prior["spec"], "rows": controls},
                sort_keys=True,
            ),
            file=file,
        )
    print("controls", c.digest(dest), [v["balanced"] for v in controls])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    train(**vars(parser.parse_args()))
