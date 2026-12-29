"""241. Reproduce 240 by independently rerunning donors in each receiving suffix."""

import json
import time

import torch

from experiments.cale import (
    atlas_calib,
    duet_head,
    duet_ops,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    trio_data,
    trio_plan,
)
from experiments.cale import keypath_replay as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def advance(groups, info, i, layer):
    if i not in trio_plan.TARGET:
        for nodes in groups.values():
            for key, h in nodes.items():
                nodes[key] = st.forward(layer, info, h).cpu()
    else:
        depth = trio_plan.TARGET.index(i)
        blank = ("0",) * depth
        anchors = {m: n[blank] for m, n in groups.items()}
        for mode, opposite in (("pass", "cut"), ("cut", "pass")):
            updated = {}
            for prefix, h in groups[mode].items():
                options = dict.fromkeys(
                    path[depth] for path in p.PATHS.values() if path[:depth] == prefix
                )
                for symbol, out in duet_head.apply(
                    layer, info, h, anchors[opposite], options
                ).items():
                    updated[(*prefix, symbol)] = out
            groups[mode] = updated
    for nodes in groups.values():
        n = len(next(iter(nodes)))
        ref = nodes[("0",) * n]
        check(torch.equal(nodes[("undo",) * n], ref), "undo trajectory")
        for x in nodes.values():
            check(
                torch.equal(ref[:, : duet_ops.U + 1], x[:, : duet_ops.U + 1]),
                "prefix restoration",
            )


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"probe-{job}.json"
    check(folder.name == p.PANELS[seed] and not dest.exists(), "destination")
    ref = p.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == trio_plan.old.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = trio_plan.tokens(seed, tok)
    check(c == trio_data.inputs()[str(seed)], "tokens")
    cases = {k: limb_gpu.initial(lm, ids, k) for k in ref["blocks"]}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                states, info, prefix, _ = item
                check(not any(prefix), "prefix")
                x, y = duet_ops.endpoint(
                    layer,
                    info["0"],
                    *duet_probe.labels(states, trio_plan.PAIRS[k % 6], vectors),
                )
                cases[k] = (
                    {"pass": {(): x}, "cut": {(): y}},
                    duet_ops.Routes(x, y, p.old.PATHS),
                    info["0"],
                )
            else:
                groups, routes, info = item
                advance(groups, info, i, layer)
                duet_ops.advance(layer, i, (routes, info))

    duet_probe.stream(lm, source, t, step)
    scores = []
    for groups, routes, info in cases.values():
        states = routes.finish()
        for mode, nodes in groups.items():
            for tag, path in p.PATHS.items():
                h = nodes[path]
                if tag != "undo" and tag[-1] in "0b":
                    pair = "".join(
                        str(int((mode == "pass") == (x == "b"))) for x in tag[:2]
                    )
                    target = f"{mode}.{pair}." + ("35" if tag[-1] == "b" else "base")
                    check(torch.equal(h, states[target]), "whole path")
                states[f"{mode}.read.{tag}"] = h
        scores.append(
            {k: st.decode(lm, head, h.cuda(), info)[0] for k, h in states.items()}
        )
    rec = {
        "seed": seed,
        "job": job,
        "blocks": ref["blocks"],
        "scores": scores,
        "rules": lab_plan.digest(p.RULES),
        "source": lab_plan.digest(ref),
    }
    p.validate(rec, ref)
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print("probe complete", seed, job, flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, p.PANELS)
