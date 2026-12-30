"""Isolate one frozen up row. The callable requires only a 2048-wide expert input."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save

from experiments.cale import pivot_caraway as p
from experiments.cale import pivot_chervil_reader as original
from experiments.cale.causal_stats import check

CALIBRATION = "fc04bcc6fdc0c553e6a8080661b750682aa4e117d0c22d89a5758f70f0fb1681"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(folder):
    controls = folder / "controls.json"
    check(sha(controls) == CALIBRATION, "calibration")
    c = json.loads(controls.read_bytes())["rows"][1]
    check(c["sign"] == 1, "orientation")
    rows, _ = original.read(folder / "reader-0.safetensors", p.READER)
    path = folder / "up140.safetensors"
    with path.open("xb") as out:
        out.write(
            save(
                {
                    "up": rows[1].clone(),
                    "threshold": torch.tensor([c["threshold"]], dtype=torch.double),
                }
            )
        )
    return path, sha(path)


def restore(path, digest):
    check(sha(path) == digest, "reader digest")
    state = load_file(str(path), device="cpu")
    check(set(state) == {"up", "threshold"}, "two tensors")
    row, t = state["up"], state["threshold"]
    check(
        row.dtype == torch.bfloat16
        and row.shape == (2048,)
        and t.dtype == torch.float64
        and t.shape == (1,)
        and torch.isfinite(row).all()
        and torch.isfinite(t).all(),
        "invalid up reader",
    )

    def predict(x):
        check(
            x.ndim == 2
            and x.shape[-1] == 2048
            and x.is_floating_point()
            and torch.isfinite(x).all(),
            "expert input",
        )
        return torch.sign((x.cpu().double() * row.double()).sum(dim=1) - t)

    return predict


def verify(folder, root=p.ROOT):
    path, digest = extract(folder)
    predict = restore(path, digest)
    d = json.loads((root / "pivot-caraway.json").read_bytes())
    counts = {
        "old": 0,
        "old_hits": 0,
        "new": 0,
        "new_hits": 0,
        "positive_hits": 0,
        "negative_hits": 0,
        "zero": 0,
        "disagree": 0,
        "task": 0,
        "top": 0,
    }
    for job in range(3):

        def read(key, job=job):
            file = root / key.format(job)
            check(sha(file) == d["hashes"][key.format(job)], "replay")
            return json.loads(file.read_bytes())["rows"]

        scores = read("pivot-589/caraway-{}.json")
        for old in (True, False):
            traces = read(
                "pivot-585/trace-{}.json" if old else "pivot-589/trace-{}.json"
            )
            check(len(traces) == (16 if old else 24), "frames")
            for i, frame in enumerate(traces):
                f = (
                    folder / "previous" if old else folder
                ) / f"bounds-{job}-{i}.safetensors"
                check(sha(f) == frame["sealed"], "bounds")
                with safe_open(str(f), framework="pt", device="cpu") as state:
                    y = predict(state.get_tensor("ref/x"))
                    b = (
                        state.get_tensor("tokens")[
                            :, 5 * (i % 2) if old else p.position(i)
                        ]
                        == 33
                    )
                correct = y == torch.where(b, 1, -1)
                group = "old" if old else "new"
                counts[group] += len(y)
                counts[group + "_hits"] += int(correct.sum())
                if old:
                    continue
                q = scores[i]
                raw = torch.tensor(q["projection"], dtype=torch.double)[:, 1]
                check(
                    y.equal(torch.sign(raw - d["controls"]["rows"][1]["threshold"])),
                    "standalone signs",
                )
                top = torch.tensor(q["baseline"], dtype=torch.double)
                disagree = (top[:, 7] > top[:, 8]) & ((top[:, 5] == 33) != b)
                for name, mask in {
                    "positive_hits": correct & b,
                    "negative_hits": correct & ~b,
                    "zero": y == 0,
                    "disagree": disagree,
                    "task": disagree & correct,
                    "top": disagree & ~correct & (y != 0),
                }.items():
                    counts[name] += int(mask.sum())
    check(
        counts["old_hits"] == counts["old"] == 3072
        and counts["new"] == 4608
        and counts["new_hits"]
        == sum(
            sum(r["reader"]["hits"]["up"])
            for frame in d["frames"].values()
            for r in frame.values()
        ),
        "coverage",
    )
    return {"sha": digest, "bytes": path.stat().st_size, **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), sort_keys=True))
