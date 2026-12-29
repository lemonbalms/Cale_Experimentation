"""Score original BF16 inputs at fixed width eight, without padding across lengths."""

import argparse
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import spacing_inputs as inputs
from experiments.cale.causal_stats import check


def prepare(lm, rows, ids, job):
    blocks = []
    check(len(rows) == len(ids) and len(rows) % 8 == 0 and job in range(3), "inputs")
    for i in range(0, len(ids), 8):
        batch = rows[i : i + 8]
        check(
            len({r["block"] for r in batch}) == 1
            and len({len(t) for t in ids[i : i + 8]}) == 1,
            "mixed batch",
        )
        if rows[i]["block"] % 3 != job:
            continue
        x = torch.tensor(ids[i : i + 8], device="cuda")
        h, kw = st.prepare(lm, x)
        blocks.append(
            {
                "x": x,
                "ids": [r["id"] for r in batch],
                "kw": kw,
                "initial": h,
                "last": torch.full(
                    (8,), x.size(1) - 1, device="cuda", dtype=torch.long
                ),
                "offset": i,
                "audit": {},
            }
        )
    check(bool(blocks) and len(blocks) * 24 == len(rows), "uneven shards")
    return blocks


@torch.inference_mode()
def run(folder, packed, source, job, pilot=False, single=False):
    dest = folder / f"plain-{job}.json"
    check(not dest.exists(), "refuse overwrite")
    check(not (pilot and single), "incompatible tasks")
    if pilot:
        seed = inputs.PILOT["seed"]
        rows = inputs.pilot()
        rules = lab_plan.digest(inputs.PILOT)
    else:
        if single:
            from experiments.cale import single_plan as p
        else:
            from experiments.cale import spacing_plan as p

        seed = p.verify(folder)
        rows = p.generate(seed)
        rules = p.SIGNED[seed]
    lm, head, tok = st.load_trunk(packed)
    ids, info = inputs.encode(rows, tok)
    if not pilot:
        check(lab_plan.digest(info) == p.INPUTS[seed], "unknown input")
    blocks = prepare(lm, rows, ids, job)
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    states = st.batch_state(blocks, ["base"])
    for b in blocks:
        del b["initial"]
    scores = {"base": {}}
    print("start", seed, job, len(blocks), info["lengths"], flush=True)
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        st.iterate(lm, head, layer, i, blocks, states, "base", None, scores)
        st.release(layer)
        if i % 10 == 9:
            print("through", i, flush=True)
    st.check_result(scores, [r for r in rows if r["block"] % 3 == job])
    full.dump(
        dest,
        {
            "seed": seed,
            "input": info,
            "rows": lab_plan.digest(rows),
            "rules": rules,
            "scores": scores["base"],
        },
    )
    print("reference", seed, job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--single", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
