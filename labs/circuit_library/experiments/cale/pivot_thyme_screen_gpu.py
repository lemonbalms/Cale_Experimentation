"""Measure paired differences of differences on 96 previous stems without retaining activations."""

import itertools
import json

import torch

from experiments.cale import full, lab_plan
from experiments.cale import pivot_sorrel_gpu as g
from experiments.cale import pivot_thyme_screen as s
from experiments.cale.causal_stats import check

prior = g.prior
base = prior.g.base
port = base.g.port


def parts(a, b, axis):
    x = (b.double() - a.double()).unflatten(0, (-1, 2))
    delta = x[:, 0] - x[:, 1]
    return (delta @ axis, delta[:, 6144:])


def measure(a, b, axis):
    check(len(a) == len(b) == 79 and a[0].equal(b[0]), "prompt endpoints")
    final = parts(a[-1], b[-1], axis)
    denom = [t.square().sum() for t in final]
    check(min(denom) > 0, "signal energy")
    trails = [parts(x, y, axis) for x, y in zip(a, b, strict=True)]
    curves = {}
    for k, name in enumerate(("P", "T")):
        curves[name] = [
            float(((z[k] - x[k]) * final[k]).sum() / denom[k])
            for x, z in itertools.pairwise(trails)
        ]
    return curves


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    out = dest / f"screen-{job}.json"
    check(
        not out.exists()
        and s.parent.spec()
        == json.loads((s.parent.ROOT / "pivot-sorrel-inputs.json").read_bytes()),
        "prior split",
    )

    def prompts(tok):
        all_frames = base.encode(tok, job, s.parent.pairs(), groups=4)
        return [all_frames[i] for i in (1, 7)]

    trails = []

    def step(layer, lm, head, i, t):
        if i < 39:
            with g.trace(layer, t, i):
                t["states"]["clean"] = port.st.forward(
                    layer, t["b"][0], t["states"]["clean"]
                ).cpu()
        else:
            trails.append(t["trail"])
            v = port.st.forward(layer, t["b"][0], t["states"]["clean"])
            first = t["b"][0]["x"][:, 40].long().to(v.device)
            mixed = lm.hyper_connection_mixer(v[:, -1:])[:, 0]
            t["out"] = prior.yew.pack(prior.pine.old.alder.a.raw(head, mixed), first)

    r = port.compute(packed, source, job, step, prompts=prompts)
    native = lab_plan.digest(r["rows"])
    check(native == s.NATIVE[job], "541 native replay")
    axis = prior.g.axis(torch.tensor(prior.g.iris.r.data()["AC"], dtype=torch.float64))
    payload = {"job": job, "native": native, "rule": s.RULE, **measure(*trails, axis)}
    full.atomic(out, json.dumps(payload, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(prior.g.iris.g.cli.cli().parse_args()))
