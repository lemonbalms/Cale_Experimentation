"""Independent implementation check. Only tokenize the recipient and its label swap."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import (
    atlas_calib,
    bank_probe,
    full,
    lab_plan,
    preflight,
    relay_runtime,
    spacing_inputs,
)
from experiments.cale import atlas_plan as p
from experiments.cale import lab_stream as st
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check


def edits(original, swapped, pair, direct, star):
    x = original.clone()
    x[:, [-40, -33]] = swapped[:, [-40, -33]]
    result = {"l": x}
    for method in p.methods(pair):
        change = (star if method == "star" else direct)[pair].squeeze(1)
        for tag, base in (("add", x), ("alone", original)):
            z = base.clone()
            z[:, 55] = (base[:, 55].float() + change).bfloat16()
            result[method + "." + tag] = z
    return result


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"replay-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    direct, star, calibration = atlas_calib.inventory(folder.parent / "atlas-224")
    check(calibration == p.inputs()["calibration"], "vectors")
    lm, head, tok = st.load_trunk(packed)
    blocks = list(range(job, 48, 3))
    only = recipients(seed)
    ids, contract = spacing_inputs.encode(only, tok)
    meta = {
        (k, j): bank_probe.batch(lm, ids[2 * k + j]) for k in blocks for j in (0, 1)
    }
    states = {k: {j: meta[k, j]["states"]["native"] for j in (0, 1)} for k in blocks}
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layers")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        hook = layer.mlp.experts.register_forward_hook(fixed)
        try:
            for k, s in states.items():
                for key, h in s.items():
                    s[key] = st.forward(layer, meta[k, int(key == 1)], h).cpu()
                if i == 23:
                    states[k] = edits(
                        s[0], s[1], only[2 * k]["letters"][:2], direct, star
                    )
        finally:
            hook.remove()
        st.release(layer)
        st.progress(i, t)
    scores = [
        {
            key: st.decode(lm, head, v.cuda(), meta[k, 0])[0]
            for key, v in states[k].items()
        }
        for k in blocks
    ]
    record = {
        "seed": seed,
        "blocks": blocks,
        "input": contract,
        "calibration": lab_plan.digest(calibration),
        "scores": scores,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("replay", seed, job, "complete", flush=True)


def recipients(seed):
    source = p.prev.old.prior.prev.first.old.prior.layout_rows(seed)
    rows = []
    for k in range(48):
        first = p.PAIRS[k % 6]
        other = "".join(x for x in "ABCD" if x not in first)
        order = first + (other[::-1] if (k // 6) % 2 else other)
        for j in (0, 1):
            rows.append(
                spacing_inputs.frame(
                    source, k, k, (k // 12) % 2, 0, order, j, -1, f"bank-{seed}-{k}-{j}"
                )
            )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "packed", "source"):
        cli.add_argument(name, type=Path)
    cli.add_argument("seed", type=int, choices=tuple(p.SEEDS))
    cli.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
