"""227. Technical replay of the first 48 old lists in study 225, without new examples."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import (
    atlas_calib,
    atlas_paths,
    atlas_plan,
    atlas_replay,
    bank_probe,
    full,
    lab_plan,
    preflight,
    relay_runtime,
    spacing_inputs,
    write24_gpu,
)
from experiments.cale import lab_stream as st
from experiments.cale import limb_ops as op
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check

SEED = 280421


def replay(layer, b, s):
    result = {}
    parts = []
    for key in ("l", "direct.add"):
        x = s[key].cuda()
        plain = st.forward(layer, b, x)
        old, grouped = write24_gpu.capture(layer, b, x, slice(None))
        z, five = op.capture(layer, b, x)
        check(torch.equal(plain, old) and torch.equal(old, z), "independent replay")
        r, a, g, e, h = five
        check(
            all(
                torch.equal(u, v)
                for u, v in zip(
                    grouped, (r, op.write(a, g), op.write(e, h)), strict=True
                )
            ),
            "three components",
        )
        parts.append(five)
        result[key] = plain.cpu()
    for code in (0, 31):
        result[f"m{code}"] = op.join(op.select(*parts, code)).cpu()
    return result, op.diagnostic(*parts)


@torch.inference_mode()
def run(folder, packed, source, job):
    t = time.monotonic()
    dest = folder / f"probe-{job}.json"
    check(folder.name == "limb-227" and not dest.exists(), "destination")
    direct, _, manifest = atlas_calib.inventory(folder.parent / "atlas-224")
    check(manifest == atlas_plan.inputs()["calibration"], "calibration")
    parent = atlas_plan.ROOT / f"atlas-225a/replay-{job}.json"
    prev = preflight.read(parent)
    check(
        lab_plan.digest(prev)
        == preflight.read(atlas_plan.ROOT / "atlas-replay.json")["hashes"][
            "atlas-225a/" + parent.name
        ],
        "old scores",
    )
    lm, head, tok = st.load_trunk(packed)
    rows = atlas_replay.recipients(SEED)
    ids, contract = spacing_inputs.encode(rows, tok)
    blocks = list(range(job, 48, 3))
    check(prev["blocks"] == blocks and contract == prev["input"], "identity")
    meta = {
        (k, j): bank_probe.batch(lm, ids[2 * k + j]) for k in blocks for j in (0, 1)
    }
    states = {k: {j: meta[k, j]["states"]["native"] for j in (0, 1)} for k in blocks}
    logs = {}
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "depth")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        hook = layer.mlp.experts.register_forward_hook(fixed)
        try:
            for k, s in states.items():
                if i == 24:
                    states[k], logs[k] = replay(layer, meta[k, 0], s)
                    continue
                for key, x in s.items():
                    s[key] = st.forward(layer, meta[k, int(key == 1)], x).cpu()
                if i == 23:
                    x = atlas_paths.hinge.replace(s[0], atlas_paths.L, s[1])
                    states[k] = {
                        "l": x,
                        "direct.add": atlas_paths.add(
                            x, direct[rows[2 * k]["letters"][:2]]
                        ),
                    }
        finally:
            hook.remove()
        st.release(layer)
        st.progress(i, t)
    records = []
    for k, old in zip(blocks, prev["scores"], strict=True):
        scores = {
            key: st.decode(lm, head, h.cuda(), meta[k, 0])[0]
            for key, h in states[k].items()
        }
        check(
            scores["m0"] == scores["l"] == old["l"]
            and scores["m31"] == scores["direct.add"] == old["direct.add"],
            "score replay",
        )
        records.append({"scores": scores, "changed": logs[k]})
    record = {
        "job": job,
        "blocks": blocks,
        "panel": SEED,
        "reference": lab_plan.digest(prev),
        "results": records,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("probe complete", job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "packed", "source"):
        cli.add_argument(name, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
