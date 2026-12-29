"""249. CPU arithmetic preflight for changing letter contrasts in actual BF16 W_V.

Use only training inputs from study 237. No model predictions are collected.
"""

import argparse
import itertools
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.cale import lab_plan, pack_model, preflight, readmap
from experiments.cale import locus_plan as p
from experiments.cale import readmap_gpu as gpu
from experiments.cale.causal_stats import check

PERMS = tuple(itertools.permutations(range(4)))
RULES = {
    "fit": p.FIT,
    "reference": p.PREVIOUS,
    "sites": p.SITES,
    "permutations": PERMS,
    "scope": "Numerical preflight on the 237 training contrasts only. All 24 maps on all three layers, both matched controls, all 576 ordered compositions. No behavior, held-out, portability or speed claim.",
    "method": "Use the verified fixed bases. Solve on the three-dimensional coordinates of the centered four-point configuration from the six training differences. Map column i to column permutation[i]. Leave the orthogonal complement unchanged. Always form the change in FP64 and store the final physical matrix in BF16.",
    "checks": "Require FP64 action on centered prototypes and group law with relative error below 1e-10, direct BF16 response error below 0.02, control response error and edit norm mismatch below 0.02, composition response error below 0.02. Compare direct and composed edits. Count exact BF16 inverse recoveries separately. Demand bitwise undo from transient XOR difference for every matrix. No alternative fit or selective removal of permutations after observing results.",
}


def prototypes(x):
    check(
        x.ndim == 2 and x.shape[0] == 96 and torch.isfinite(x).all().item(),
        "training shape",
    )
    means = x.double().reshape(16, 6, -1).mean(0)
    incidence = torch.zeros(6, 4, dtype=torch.double)
    for i, pair in enumerate(p.PAIRS):
        a, b = map("ABCD".index, pair)
        incidence[i, a], incidence[i, b] = -1, 1
    return means.T @ incidence / 4


def maps(centers, basis):
    check(centers.shape == (basis.shape[0], 4) and basis.shape[1] == 3, "letter basis")
    c = basis.T @ centers
    check(
        int(torch.linalg.matrix_rank(c)) == 3
        and torch.allclose(basis @ c, centers, rtol=1e-9, atol=1e-10),
        "fit span",
    )
    inv = torch.linalg.pinv(c)
    return {pi: c[:, list(pi)] @ inv for pi in PERMS}


def update(w, basis, small, right):
    return w + (w @ basis) @ (small - torch.eye(3, dtype=w.dtype)) @ right.T


def compose(pi, sigma):
    return tuple(pi[i] for i in sigma)


def relative(x, y):
    return float((x - y).norm() / y.norm())


def word(pi):
    return "".join("ABCD"[i] for i in pi)


def audit(source, centers, space):
    check(source.dtype == torch.bfloat16, "source precision")
    w = source.double()
    basis = space[0]
    ops = maps(centers, basis)
    original = w @ centers
    check(float(original.norm()) > 0, "zero response")
    ident = PERMS[0]
    rows = {}
    group_error = 0.0
    for pi, transform in ops.items():
        target = original[:, list(pi)]
        full = update(w, basis, transform, basis)
        error = relative(full @ centers, target)
        changed = full.to(source.dtype)
        direct = relative(changed.double() @ centers, target)
        norm = float((changed.double() - w).norm())
        check((norm == 0) == (pi == ident), "identity")
        patch = changed.view(torch.int16) ^ source.view(torch.int16)
        restored = (changed.view(torch.int16) ^ patch).view(torch.bfloat16)
        check(torch.equal(restored.view(torch.int16), source.view(torch.int16)), "undo")
        controls = []
        if pi != ident:
            for right in space[1:]:
                control = update(w, basis, transform, right).to(source.dtype).double()
                ratio = float((control - w).norm()) / norm
                controls.append([ratio, relative(control @ centers, original)])
        composition = {}
        for sigma, second in ops.items():
            pair = compose(pi, sigma)
            group_error = max(group_error, relative(transform @ second, ops[pair]))
            twice = update(changed.double(), basis, second, basis).to(source.dtype)
            actual = relative(twice.double() @ centers, original[:, list(pair)])
            composition[word(sigma)] = actual
            if pair == ident:
                inverse_count = int(
                    (twice.view(torch.int16) != source.view(torch.int16)).sum()
                )
                inverse_error = actual
        rows[word(pi)] = {
            "edited": gpu.fingerprint(changed),
            "fp64": error,
            "bf16": direct,
            "frob": norm,
            "controls": controls,
            "composition": composition,
            "inverse_changed": inverse_count,
            "inverse_error": inverse_error,
        }
    metrics = {
        "action": max(r["fp64"] for r in rows.values()),
        "group": group_error,
        "direct": max(r["bf16"] for r in rows.values()),
        "composed": max(max(r["composition"].values()) for r in rows.values()),
        "ratio_error": max(abs(c[0] - 1) for r in rows.values() for c in r["controls"]),
        "control_error": max(c[1] for r in rows.values() for c in r["controls"]),
        "inverse": max(r["inverse_error"] for r in rows.values()),
        "exact_inverse_nonidentity": sum(
            r["inverse_changed"] == 0 for k, r in rows.items() if k != word(ident)
        ),
    }
    metrics["eligible"] = max(metrics["action"], metrics["group"]) < 1e-10 and all(
        metrics[k] < 0.02
        for k in ("direct", "control_error", "ratio_error", "composed")
    )
    return {"check": metrics, "rows": rows}


def training(root, site):
    samples = []
    for seed in p.trio_plan.COHORTS["237"]:
        panel = [None] * 48
        folder = root / readmap.PANELS[seed]
        for j in range(3):
            key = str(site)
            z = load_file(folder / f"private-{j}.safetensors")[key]
            check(
                gpu.fingerprint(z)
                == preflight.read(folder / f"map-{j}.json")["private"][key],
                "calibration digest",
            )
            panel[j::3] = z.unbind(0)
        samples.extend(panel)
    return torch.stack(samples)


@torch.inference_mode()
def run(root, source):
    pilot = p.previous()
    spaces, digest = gpu.calibrated(root)
    check(digest == p.FIT, "fit")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    sites = {}
    for i in p.SITES:
        w = pack_model.tensor(
            source, index, f"{preflight.PREFIX}{i}.self_attn.v_proj.weight"
        )
        ref = pilot["basis"][str(i)]
        check(
            gpu.fingerprint(w) == ref["weight"]
            and [gpu.fingerprint(u) for u in spaces[i]] == ref["spaces"],
            "source hash",
        )
        centers = prototypes(training(root, i))
        sites[str(i)] = audit(w, centers, spaces[i])
        check(gpu.fingerprint(w) == ref["weight"], "source mutation")
    return {
        "rules": lab_plan.digest(RULES),
        "sites": sites,
        "eligible": all(v["check"]["eligible"] for v in sites.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.parent, args.source), allow_nan=False, indent=2))
