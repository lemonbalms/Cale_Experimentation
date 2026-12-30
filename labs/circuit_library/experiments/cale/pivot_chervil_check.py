"""Verify deployment on sealed native rows and run the retrospective NB/ND check."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from experiments.cale import pivot_chervil_reader as reader
from experiments.cale.causal_stats import check


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def confirm(x, w, z):
    # Independent FP64 scalar products and sigmoid instead of the batched SiLU module.
    raw = x.double() @ w.double().T

    def response(offset):
        g, u = (raw + offset).unbind(1)
        return g * torch.sigmoid(g) * u

    v = response(z[0]) - response(z[1])
    value = reader.predict(x, w, z)
    check(torch.allclose(v, value[:, 0], atol=1e-11, rtol=1e-10), "scalar prediction")
    return value


def analyze(x, y, table, label):
    for k, indices in enumerate(("NB", "ND")):
        truth = y[k::2] == 33
        check(
            bool((truth == (label.endswith("last") and k == 0)).all()),
            "retrospective endpoint",
        )
        target = table.setdefault(indices + "." + label, [0, 0, 0, 0])
        target[0] += len(truth)
        for j in range(3):
            v = x[k::2, j]
            target[1 + j] += int(torch.where(truth, v < 0, v > 0).sum())


@torch.inference_mode()
def run(root, current, earlier):
    dest = root / "pivot-585"
    summary = load(root / "pivot-sumac.json")
    runs = [load(dest / f"chervil-{j}.json") for j in range(3)]
    sha = runs[0]["reader"]
    params = reader.read(current / "reader-0.safetensors", sha)
    n = 0
    table = {}
    for j, data in enumerate(runs):
        check(
            data["reader"] == sha == digest(current / f"reader-{j}.safetensors"),
            "identical modules",
        )
        for prior, path, ids in [
            (True, earlier, (*range(4), *range(12, 16))),
            (False, current, range(16)),
        ]:
            name = f"pivot-{569 if prior else 585}/trace-{j}.json"
            seal = summary["hashes"][name] if prior else data["trace"]
            check(digest(root / name) == seal, "source hash")
            trace = load(root / name)
            for i in ids:
                f = path / f"bounds-{j}-{i}.safetensors"
                check(digest(f) == trace["rows"][i]["sealed"], "native only")
                with safe_open(str(f), framework="pt", device="cpu") as inp:
                    x = inp.get_tensor("ref/x")
                    value = confirm(x, *params)
                    if prior:
                        labels = [
                            "copy_first",
                            "copy_last",
                            "report_first",
                            "report_last",
                        ]
                        truth = inp.get_tensor("tokens")[:, 5 * (i % 2)]
                        analyze(value, truth, table, labels[i % 4])
                    else:
                        saved = torch.tensor(
                            data["rows"][i]["prediction"], dtype=torch.double
                        )
                        check(value.equal(saved[:, :3]), "standalone deployment")
                        n += len(x)
    check(
        n == 3072 and len(table) == 8 and all(t[0] == 192 for t in table.values()),
        "coverage",
    )
    return {"reader": sha, "verified": n, "retrospective": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "current", "earlier"):
        parser.add_argument(key, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))
