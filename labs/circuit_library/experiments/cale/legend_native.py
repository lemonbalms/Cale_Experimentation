"""Full original BF16 reference. Batch eight neighboring masks without padding."""

import sys
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import legend_plan as m
from experiments.cale.causal_stats import check


def prepare(lm, rows, ids, shard):
    blocks = []
    for i in range(0, len(ids), 8):
        if shard is not None and rows[i]["block"] % 3 != shard:
            continue
        x = torch.tensor(ids[i : i + 8], device="cuda")
        h, kw = st.prepare(lm, x)
        blocks.append(
            {
                "x": x,
                "ids": [r["id"] for r in rows[i : i + 8]],
                "kw": kw,
                "initial": h,
                "last": torch.full(
                    (8,), x.size(1) - 1, device="cuda", dtype=torch.long
                ),
                "offset": i,
                "audit": {},
            }
        )
    check(len(blocks) == (192 if shard is None else 64), "coverage")
    return blocks


def encode(rows, form, tok):
    ids, info = m.encoded(rows, form, tok)
    print(
        "validated",
        form,
        info["tokens"],
        [v["length"] for v in info["sites"][:2]],
        flush=True,
    )
    return ids, info


@torch.inference_mode()
def run(root, packed, source, seed, job):
    out = root / m.SEEDS[seed]
    rows = m.p.generate(seed)
    if seed == m.TRAIN:
        forms = m.FORMATS[2 * job : 2 * job + 2] if job >= 0 else m.FORMATS
        seal = m.SCREEN
        shard = None
    else:
        from experiments.cale import legend_freeze

        seal = legend_freeze.verify(root, seed)
        forms = (seal["form"],)
        shard = job
    check(out.is_dir() and preflight.read(out / "rules.json") == seal, "rules")
    if job < 0:
        tok = preflight.check_tokenizer(packed)
        data = {k: encode(rows, k, tok)[1] for k in forms}
        full.dump(out / "inputs.json", data)
        return
    lm, head, tok = st.load_trunk(packed)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    for form in forms:
        path = out / ((form if shard is None else f"plain-{job}") + ".json")
        if path.exists():
            print("already present", path, flush=True)
            continue
        ids, info = encode(rows, form, tok)
        if shard is not None:
            check(lab_plan.digest(info) == seal["inputs"][str(seed)], "unsealed IDs")
        blocks = prepare(lm, rows, ids, shard)
        states = st.batch_state(blocks, ["base"])
        for b in blocks:
            del b["initial"]
        scores = {"base": {}}
        t = time.monotonic()
        for i, layer in enumerate(lm.layers):
            layer.mlp.experts = st.raw_experts(source, index, i)
            st.iterate(lm, head, layer, i, blocks, states, "base", None, scores)
            st.release(layer)
            if i in (0, 9, 19, 29, 39):
                print(form, job, i + 1, round(time.monotonic() - t, 1), flush=True)
        st.check_result(
            scores, [r for r in rows if shard is None or r["block"] % 3 == shard]
        )
        full.dump(
            path,
            {
                "seed": seed,
                "form": form,
                "rules": lab_plan.digest(seal),
                "rows": lab_plan.digest(rows),
                "input": info,
                "scores": scores["base"],
            },
        )
        del blocks, b, states
        print("finished", seed, form, job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:]))
