"""Recompute two opposite norm-matched perpendicular controls using the 386 subjects."""

import json
from functools import partial

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_port_gpu as original
from experiments.cale import pivot_turn as p
from experiments.cale.causal_stats import check


def rotate(z, target, *, side):
    change = target.float() - z.float()
    a, b = change.unflatten(-1, (4, -1)).chunk(2, -1)
    direction = torch.cat((-b, a), dim=-1).flatten(-2)
    check(side in p.SIDES, "direction")
    if side == "negative":
        direction = -direction
    other, _ = plane.match(z, target, direction)
    d = change.double()
    control = other.double() - z.double()
    stats = torch.stack((d.square().sum(-1), (d * control).sum(-1)), dim=1)
    return other, stats


def twins(layer, lm, head, i, t):
    if i < 38:
        original.step(layer, lm, head, i, t)
        return
    if i == 38:
        t["copies"] = {side: dict(t) for side in p.SIDES}
    for side, trial in t["copies"].items():
        original.step(layer, lm, head, i, trial, control=partial(rotate, side=side))
    if i == 39:
        t["out"] = {side: trial["out"] for side, trial in t["copies"].items()}


def run(dest, packed, source, folder, job):
    path = dest / f"turn-{job}.json"
    check(
        dest.name == "pivot-387"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-turn-inputs.json") == p.spec(),
        "freeze",
    )
    old = p.ROOT / f"pivot-386/port-{job}.json"
    ref = preflight.read(old)
    out = original.compute(packed, source, job, twins)
    check(all(out[k] == ref[k] for k in ref if k != "rows"), "same run")
    for rec, prior in zip(out["rows"], ref["rows"], strict=True):
        for row in rec.values():
            for field in ("scores", "movement", "matches"):
                for key, v in prior[field].items():
                    if not key.startswith("other"):
                        check(row[field][key] == v, "original comparison")
    out["control_spec"] = p.spec()
    out["reference"] = original.capture.file_hash(old)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
