"""Seal terminal states and score only original answers for prospective strata."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_chervil as p
from experiments.cale import pivot_sumac_gpu as s
from experiments.cale.causal_stats import check
from experiments.cale.pivot_anise_gpu import native

g, m = s.g, s.m


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    check(
        dest.name == "pivot-585"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-chervil-inputs.json"),
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-581/trace-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    n = 0
    params = restore = None
    info = {}

    def step(layer, lm, head, i, t):
        nonlocal n, params, restore
        if i == 0:
            t.update(n=n, calls=[], geometry={})
            n += 1
        if i < 38:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        if i == 38:
            if t["n"] == 0:
                params, restore, info["blocks"] = m.configure(
                    layer.linear_attn.out_proj, folder, job
                )
                check(info["blocks"] == prev["blocks"], "prior U")
            s.early(layer, t, params, restore)
        else:
            s.record(layer, lm, head, t, folder, job)
            native(t, lm, head, folder, job)
        print("verified", i, t["n"] + 1, flush=True)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(out["weights"] == prev["weights"] and len(out["rows"]) == n == 16, "coverage")
    out.update(spec=p.spec(), fold=counters, **info)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
