"""Checkpoint verified layer 37 outputs to replay different suffix interventions."""

import json
from unittest.mock import patch

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_hyssop as p
from experiments.cale import pivot_mace_gpu as old
from experiments.cale.causal_stats import check
from experiments.cale.pivot_clary_prefix import store

port = old.g.port
sha = port.capture.file_hash


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    check(
        dest.name == "pivot-613"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-hyssop-inputs.json")
        and sha(folder / "axes.safetensors") == p.AXIS,
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-609/prefix-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    seals = []

    def step(layer, lm, head, i, t):
        if i >= 38:
            return
        old.g.base.fold.step(old.g.base.g, layer, lm, head, i, t, counters)
        if i == 37:
            state = t.pop("states")["clean"]
            check(state.roll(17, 0).equal(t.pop("roll")), "checkpoint permutation")
            tag = store(folder, job, len(seals), state)
            seals.append(tag)
            t["out"] = tag

    with patch.object(old.g.base.fold, "Fold", old.PrefixFold):
        out = port.compute(
            packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
        )
    check(
        out["weights"] == prev["weights"]
        and out["rows"] == seals
        and len(set(seals)) == 24,
        "coverage",
    )
    out.update(
        axis=p.AXIS, spec=p.spec(), fold=counters, permutation_layers=38, undo_layers=0
    )
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("prefix ready", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
