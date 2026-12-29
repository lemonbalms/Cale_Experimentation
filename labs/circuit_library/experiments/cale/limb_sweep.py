"""Compute all four crossing schedules with a constant expert grid."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import (
    atlas_calib,
    atlas_paths,
    full,
    lab_plan,
    limb_gpu,
    preflight,
    relay_runtime,
)
from experiments.cale import lab_stream as st
from experiments.cale import limb_ops as ops
from experiments.cale import limb_plan as p
from experiments.cale import limb_trace as sweep
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check


def interchange(a, b):
    check(
        a.shape == b.shape and torch.equal(a[:, : ops.U], b[:, : ops.U]),
        "earlier dependency",
    )
    x, y = a.clone(), b.clone()
    x[:, ops.U] = b[:, ops.U]
    y[:, ops.U] = a[:, ops.U]
    return x, y


def boundary(s, i):
    x, y = s["l"], s["u1"]
    check(
        torch.equal(x, s["undo.l"]) and torch.equal(y, s["undo.u1"]),
        "endpoint restoration",
    )
    if i == 25:
        a, b = y, x
    else:
        a, b = s[f"after.{i - 1}"], s[f"until.{i - 1}"]
    check(
        torch.equal(a[:, : ops.U + 1], y[:, : ops.U + 1])
        and torch.equal(b[:, : ops.U + 1], x[:, : ops.U + 1]),
        "prefix through U",
    )
    s[f"after.{i}"], s[f"until.{i}"] = interchange(x, y)
    only, skip = interchange(a, b)
    s[f"only.{i}"], s[f"skip.{i}"] = only, skip
    reset, rescue = interchange(only, skip)
    check(torch.equal(reset, a) and torch.equal(rescue, b), "schedule undo")
    s["undo.l"], s["undo.u1"] = interchange(s[f"after.{i}"], s[f"until.{i}"])


def advance(layer, i, item):
    s, meta, *_ = item
    if i == 24:
        x, left = ops.capture(layer, meta["0"], s["l"].cuda())
        _, right = ops.capture(layer, meta["0"], s["plus"].cuda())
        y = x.clone()
        y[:, ops.U] = ops.join(ops.select(left, right, 1))[:, ops.U]
        s.clear()
        s.update(l=x.cpu(), u1=y.cpu())
        s["undo.l"], s["undo.u1"] = interchange(*interchange(s["l"], s["u1"]))
        return
    for k, h in s.items():
        s[k] = st.forward(layer, meta["0"], h).cpu()
    boundary(s, i)


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"trace-{job}.json"
    check(folder.name == sweep.PANELS[seed] and not dest.exists(), "destination")
    path = f"{p.SEEDS[seed]}/edit-{job}.json"
    old = preflight.read(folder.parent / path)
    check(
        lab_plan.digest(old)
        == preflight.read(p.ROOT / "limb-report.json")["hashes"][path],
        "reference",
    )
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == p.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = p.tokens(seed, tok)
    check(c == p.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 24, 3))
    cases = [limb_gpu.initial(lm, ids, k) for k in blocks]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        hook = layer.mlp.experts.register_forward_hook(fixed)
        try:
            for k, item in zip(blocks, cases, strict=True):
                if i < 24:
                    limb_gpu.step(layer, i, item, None, None, False)
                    if i == 23:
                        s = item[0]
                        l = atlas_paths.hinge.replace(s["0"], atlas_paths.L, s["1"])
                        s.clear()
                        s.update(l=l, plus=atlas_paths.add(l, vectors[p.PAIRS[k % 6]]))
                else:
                    advance(layer, i, item)
        finally:
            hook.remove()
        st.release(layer)
        st.progress(i, t)
    scores = []
    for k, (s, info, prefix, _) in zip(blocks, cases, strict=True):
        check(not any(prefix) and set(s) == set(sweep.KEYS), "sweep")
        z = {key: st.decode(lm, head, h.cuda(), info["0"])[0] for key, h in s.items()}
        for key in ("l", "u1"):
            check(
                z[key]
                == z["undo." + key]
                == old["results"][old["blocks"].index(k)]["scores"][key],
                "replay",
            )
        scores.append(z)
    record = {
        "job": job,
        "seed": seed,
        "blocks": blocks,
        "scores": scores,
        "reference": lab_plan.digest(old),
        "rules": lab_plan.digest(sweep.RULES),
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("trace complete", seed, job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("seed", type=int, choices=tuple(sweep.PANELS))
    cli.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
