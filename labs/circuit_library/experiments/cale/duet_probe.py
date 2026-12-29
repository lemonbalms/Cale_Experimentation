"""Verify all study 230 schedules using a new layer-input algorithm."""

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
from experiments.cale import duet_ops as op
from experiments.cale import duet_route as route
from experiments.cale import lab_stream as st
from experiments.cale import limb_plan as old
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check


def stream(lm, source, t, step):
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "depth")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        hook = layer.mlp.experts.register_forward_hook(fixed)
        try:
            step(i, layer)
        finally:
            hook.remove()
            st.release(layer)
        st.progress(i, t)


def labels(states, pair, vectors):
    l = atlas_paths.hinge.replace(states["0"], atlas_paths.L, states["1"])
    return l, atlas_paths.add(l, vectors[pair])


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"probe-{job}.json"
    check(folder.name == route.PROBES[seed] and not dest.exists(), "destination")
    prior = route.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = old.tokens(seed, tok)
    check(c == old.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 24, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                s, info, prefix, _ = item
                check(not any(prefix), "prefix")
                l, plus = labels(s, old.PAIRS[k % 6], vectors)
                cases[k] = (
                    op.Routes(*op.endpoint(layer, info["0"], l, plus), route.legacy()),
                    info["0"],
                )
            else:
                op.advance(layer, i, item)

    stream(lm, source, t, step)
    scores = []
    for (model, info), ref in zip(cases.values(), prior["scores"], strict=True):
        z = {
            k: st.decode(lm, head, h.cuda(), info)[0] for k, h in model.finish().items()
        }
        check(z == ref, "all 64 schedules")
        scores.append(z)
    rec = {
        "job": job,
        "seed": seed,
        "blocks": blocks,
        "scores": scores,
        "source": lab_plan.digest(prior),
        "rules": lab_plan.digest(route.PROTOCOL),
    }
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print("probe complete", seed, job, flush=True)


def cli(fn, seeds, phases=()):
    parser = argparse.ArgumentParser(description=fn.__doc__)
    for key in ("folder", "packed", "source"):
        parser.add_argument(key, type=Path)
    parser.add_argument("seed", type=int, choices=tuple(seeds))
    parser.add_argument("job", type=int, choices=range(3))
    if phases:
        parser.add_argument("phase", choices=phases)
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        fn(**vars(parser.parse_args()))


if __name__ == "__main__":
    cli(run, route.PROBES)
