"""253. Test a single common correction on historical, unmodified inputs only."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.cale import crossing_center as c
from experiments.cale import lab_plan, pack_model, preflight, readmap_gpu, trio_plan
from experiments.cale import locus_permute as algebra
from experiments.cale.causal_stats import check


def inputs(root, group, site):
    chunks = []
    for seed in trio_plan.COHORTS[group]:
        directory = root / c.PANELS[seed]
        rows = [None] * 48
        for job in range(3):
            key = str(site)
            value = load_file(directory / f"private-{job}.safetensors")[key]
            meta = preflight.read(directory / f"calib-{job}.json")
            check(
                readmap_gpu.fingerprint(value) == meta["private"][key]
                and value.shape[:2] == (16, 6)
                and torch.isfinite(value).all().item(),
                "calibration evidence",
            )
            rows[job::3] = value.unbind(0)
        chunks.extend(rows)
    x = torch.stack(chunks)[:, :2].flatten(0, 1)
    y = torch.tensor([c.p.ABC.index(k) for k in "".join(trio_plan.PAIRS) * 16])
    check(
        x.shape[0] == len(y) == 192 and y.bincount().tolist() == [48] * 4,
        "native balance",
    )
    return x, y


def summarize(actual, target, bias):
    scale = target.square().sum()
    check(float(scale) > 0, "missing expected signal")
    residual = actual - target
    errors = {
        name: float((residual + sign * bias).square().sum())
        for name, sign in (("raw", 0), ("centered", -1), ("reverse", 1))
    }
    offset = float(bias.square().sum() * len(target))
    alignment = float((bias * target).sum())
    return {
        "expected_sq": float(scale),
        "offset_sq": offset,
        "residual_sq": errors,
        "dot": alignment,
    }


def measure(x, y, w, centers, edit, bias, perm):
    observed = x @ edit.T
    y2 = perm[y]
    empirical = torch.stack([x[y == i].mean(0) for i in range(4)])
    reference = (centers.T[y2] - centers.T[y]) @ w.T
    natural = (empirical[y2] - empirical[y]) @ w.T
    table = {}
    for idx, key in enumerate(c.p.ABC):
        selected = y == idx
        table[key] = {
            name: summarize(observed[selected], expected[selected], bias)
            for name, expected in (("contrast", reference), ("empirical", natural))
        }
    return table


@torch.inference_mode()
def run(root, source):
    manifest = c.verify(root)
    sites = {}
    matrices = c.p.reference()
    spaces, digest = readmap_gpu.calibrated(root)
    check(digest == c.p.old.FIT, "calibration")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    for i in c.p.old.SITES:
        original = pack_model.tensor(
            source, index, f"{preflight.PREFIX}{i}.self_attn.v_proj.weight"
        )
        ref = matrices[str(i)]
        check(readmap_gpu.fingerprint(original) == ref["BADC.restore"], "original")
        w = original.double()
        center = algebra.prototypes(algebra.training(root, i))
        P = spaces[i][0]
        rotations = algebra.maps(center, P)
        cases = {grp: inputs(root, grp, i) for grp in ("237", "238")}
        mu = cases["237"][0].mean(0)
        results = {}
        for word in c.p.MAPS:
            change = tuple(map(c.p.ABC.index, word))
            operator = rotations[change]
            for kind, right in zip(c.p.EDITS, spaces[i], strict=True):
                tag = word + "." + kind
                mapped = algebra.update(w, P, operator, right).bfloat16()
                check(readmap_gpu.fingerprint(mapped) == ref[tag], "map drift")
                delta = mapped.double() - w
                bias = delta @ mu
                check(
                    torch.isfinite(bias).all().item() and float(bias.norm()) > 0, "bias"
                )
                results[tag] = {
                    "signature": readmap_gpu.fingerprint(bias),
                    "panels": {
                        grp: measure(x, y, w, center, delta, bias, torch.tensor(change))
                        for grp, (x, y) in cases.items()
                    },
                }
        sites[str(i)] = results
    return {"rules": lab_plan.digest(c.RULES), "hashes": manifest, "sites": sites}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), allow_nan=False, indent=2)
    )
