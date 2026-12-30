"""Build a pair of reusable codes from prior states without opening any new inputs."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_anise_replay as a
from experiments.cale import pivot_dill as p
from experiments.cale.causal_stats import check


def unit(x):
    length = x.norm(dim=-1, keepdim=True)
    check(torch.isfinite(length).all() and (length > 0).all(), "nonzero code")
    return x / length


def summarize(x):
    # Dimensions: panel, wording, cue, answer (D then B), stem, coordinate.
    check(x.shape == (2, 2, 2, 2, 96, 4) and x.dtype == torch.float64, "prior codes")
    radius = torch.quantile(x.norm(dim=-1).flatten(), 0.5)
    mean = unit(x).mean((0, 1, 2, 4))
    return radius * unit(mean)


def index(bound, cue):
    # BD: x[0] is B, x[-1] is D. DB: x[0] is D, x[-1] is B.
    return int(bound == cue)


@torch.inference_mode()
def build(previous, folder):
    dest = folder / "library.json"
    path = folder / "codes.safetensors"
    bank = folder / "bank.safetensors"
    check(not any(f.exists() for f in (dest, path, bank)), "new private files")
    base = p.ROOT / "pivot-573"
    original = preflight.read(p.ROOT / "pivot-anise.json")
    check(
        original["spec"] == p.old.spec() and original["tails"] == p.old.TAILS, "prior"
    )
    x = torch.full((2, 2, 2, 2, 96, 4), torch.nan, dtype=torch.float64)
    seals = []
    for j in range(3):
        source = base / f"trace-{j}.json"
        check(
            a.sha(source) == original["hashes"][f"pivot-573/trace-{j}.json"], "source"
        )
        rec = preflight.read(source)
        path_w = folder / f"path-{j}.safetensors"
        digest = preflight.read(base / f"anise-{j}.json")["prior"]
        check(
            a.sha(path_w) == digest and a.sha(previous / path_w.name) == digest,
            "prior weights",
        )
        w = load_file(str(path_w))
        basis = a.axes.axes(
            torch.stack([w[k][i] for i in (0, 1) for k in ("gate", "up")])
        )[2]
        for panel in range(2):
            for bound in range(2):
                for label in range(4):
                    i = 12 * panel + 4 * (bound + 1) + label
                    tok, states = a.read_state(previous, rec, j, i, "cpu")
                    cue = label % 2
                    letter = index(bound, cue)
                    check((tok[1::2, 5 * cue] == (35, 33)[letter]).all(), "donor label")
                    diff = (
                        states["ref"]["x"][1::2].double()
                        - states["rest"]["x"][1::2].double()
                    )
                    x[panel, label // 2, cue, letter, j::3] = diff @ basis.T
                    seals.append(rec["rows"][i]["sealed"])
    check(len(set(seals)) == 48 and torch.isfinite(x).all(), "donor coverage")
    y = summarize(x)
    save_file({"coordinates": x}, str(path))
    save_file({"DB": y.contiguous()}, str(bank))
    check(
        load_file(str(bank))["DB"].equal(y)
        and load_file(str(path))["coordinates"].equal(x),
        "portable files",
    )
    report = {
        "source": p.old.spec(),
        "prior": digest,
        "bank": a.sha(bank),
        "codes": a.sha(path),
        "donors": 1536,
        "numbers": y.numel(),
        "bytes": bank.stat().st_size,
    }
    full.atomic(dest, json.dumps(report, sort_keys=True) + "\n")
    print("sealed", a.sha(dest), report["bank"], report["bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("folder", type=Path)
    build(**vars(parser.parse_args()))
