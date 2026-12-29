"""224. Fit six differences on donors from 222. Never export hidden vectors."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import bank_probe, full, lab_plan, preflight, relay_runtime
from experiments.cale import bank_transfer as parent
from experiments.cale import lab_stream as st
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check

PAIRS = ("AB", "AC", "AD", "BC", "BD", "CD")


def fingerprint(x):
    check(
        x.ndim == 3
        and x.shape[:2] == (1, 1)
        and x.dtype == torch.float32
        and x.isfinite().all()
        and x.norm() > 0,
        "contrast",
    )
    return {
        "size": x.numel(),
        "sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
        "norm": float(x.double().norm()),
    }


def compose(star):
    check(set(star) == set(PAIRS[:3]), "anchor edges only")
    return {x + y: star["A" + y] - star["A" + x] for x, y in PAIRS[3:]}


def inventory(folder):
    vectors = {}
    records = {}
    for j in range(3):
        obj = preflight.read(folder / f"calib-{j}.json")
        shard = load_file(folder / f"private-{j}.safetensors")
        check(obj["job"] == j and set(shard) == set(PAIRS[j::3]), "keys")
        check(obj["inputs"] == inputs() and obj["members"] == members(j), "provenance")
        check(
            obj["vectors"] == {k: fingerprint(v) for k, v in shard.items()},
            "changed vector",
        )
        records[str(j)] = lab_plan.digest(obj)
        vectors.update(shard)
    synthetic = compose({k: vectors[k] for k in PAIRS[:3]})
    geometry = {}
    for key, s in synthetic.items():
        x, y = vectors[key].flatten().double(), s.flatten().double()
        geometry[key] = fingerprint(s) | {
            "cosine": float(x @ y / (x.norm() * y.norm())),
            "relative_error": float((x - y).norm() / x.norm()),
        }
    return vectors, synthetic, {"records": records, "geometry": geometry}


def inputs():
    return {
        str(s): lab_plan.digest(parent.inputs()[str(s)]) for s in parent.COHORTS["222"]
    }


def members(job):
    return {
        key: [
            [seed, k]
            for seed in parent.COHORTS["222"]
            for k in range(PAIRS.index(key), 48, 6)
        ]
        for key in PAIRS[job::3]
    }


@torch.inference_mode()
def run(folder, packed, source, job):
    t = time.monotonic()
    dest = folder / f"calib-{job}.json"
    private = folder / f"private-{job}.safetensors"
    check(
        folder.name == "atlas-224" and not private.exists() and not dest.exists(),
        "destination",
    )
    lm, _, tok = st.load_trunk(packed)
    batches = {}
    for s in parent.COHORTS["222"]:
        ids, c = parent.tokens(s, tok)
        check(lab_plan.digest(c) == inputs()[str(s)], "222 input")
        for k in range(job, 48, 3):
            for r in (12, 13):
                batches[s, k, r] = bank_probe.batch(lm, ids[16 * k + r])
    h = {key: b["states"].pop("native") for key, b in batches.items()}
    for b in batches.values():
        b["states"].clear()
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        hook = layer.mlp.experts.register_forward_hook(fixed)
        try:
            for key, b in batches.items():
                h[key] = st.forward(layer, b, h[key]).cpu()
        finally:
            hook.remove()
        for s, k, r in batches:
            if r == 12:
                check(torch.equal(h[s, k, 12][:, :54], h[s, k, 13][:, :54]), "prefix")
        st.release(layer)
        st.progress(i, t)
        if i == 23:
            break
    check(i == 23, "layer")
    u = parent.old.U
    means = {}
    for key, lists in members(job).items():
        diffs = [
            h[s, k, 13][:, u].float() - h[s, k, 12][:, u].float() for s, k in lists
        ]
        check(len(diffs) == 16, "sample")
        means[key] = torch.stack(diffs).double().mean(0).float()
    record = {
        "job": job,
        "inputs": inputs(),
        "members": members(job),
        "vectors": {k: fingerprint(v) for k, v in means.items()},
    }
    save_file(means, private)
    full.atomic(dest, json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("calibrated", job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "packed", "source"):
        cli.add_argument(name, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
