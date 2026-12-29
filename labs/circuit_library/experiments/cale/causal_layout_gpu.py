"""Exchange query and readout states across displaced answer letters."""

import argparse
import time
from pathlib import Path

import torch

from experiments.cale import causal_layout as plan
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def markers(batch, expected):
    points = []
    ids = batch["ids"]
    check(len(ids) % 4 == 0, "incomplete quartet")
    for j in range(0, len(ids), 4):
        labels = expected[ids[j]]
        check(labels == ids[j : j + 4], "crossed quartet")
        seqs = [
            batch["x"][i, : int(batch["last"][i]) + 1].tolist() for i in range(j, j + 4)
        ]
        split = plan.bounds(seqs)
        points.extend([split] * 4)
    return torch.tensor(points)


def exchange(h, bounds, last, arm):
    arm = arm.removeprefix("early_")
    # Rows are layout A indices 1,2 followed by layout B indices 1,2.
    offset = {"cross": 3, "layout": 2}.get(arm, 1)
    donor = torch.arange(len(h)) ^ offset
    pos = torch.arange(h.shape[1])[None, :]
    after = (pos > bounds[:, 0, None]) & (pos <= last[:, None])
    region = {
        "suffix": after,
        "cross": after,
        "layout": after,
        "question": after & (pos < bounds[:, 1, None]),
        "options": after & (pos >= bounds[:, 1, None]),
        "last": pos == last[:, None],
    }[arm]
    return torch.where(region.view(*region.shape, *([1] * (h.ndim - 2))), h[donor], h)


@torch.inference_mode()
def run(out, packed, source, group):
    start = time.monotonic()
    rules = plan.contract()
    check(preflight.read(out / "rules.json") == rules, "different design")
    target = out / f"{group}.json"
    check(not target.exists(), "already scored")
    rows = [r for r in plan.items() if r["group"] == group]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    public = [{k: r[k] for k in ("id", "question", "options")} for r in rows]
    batches = list(st.blocks(lm, tok, public, 12))
    expected = {
        rows[j]["id"]: [r["id"] for r in rows[j : j + 4]]
        for j in range(0, len(rows), 4)
    }
    bounds = [markers(b, expected) for b in batches]
    print("bounds", torch.cat(bounds).unique(dim=0).tolist(), flush=True)
    state = st.batch_state(batches, ["base"])
    scores = {k: {} for k in plan.ARMS}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        for k in list(state):
            st.iterate(lm, head, layer, i, batches, state, k, None, scores)
        if i in (19, 27):
            for k in plan.ARMS[1:]:
                if (i == 19) != k.startswith("early_"):
                    continue
                state[k] = []
                for h, b, pt in zip(state["base"], batches, bounds, strict=True):
                    if k.endswith("question"):
                        cross = torch.arange(len(h)) ^ 2
                        # Layout changes cannot influence any preceding state.
                        for j in range(len(h)):
                            edge = int(pt[j, 1])
                            check(
                                torch.equal(h[j, :edge], h[cross[j], :edge]),
                                "layout leaked",
                            )
                    state[k].append(exchange(h, pt, b["last"].cpu(), k))
        st.release(layer)
        st.progress(i, start)
    st.check_result(scores, rows)
    full.dump(
        target,
        {
            "rules": lab_plan.digest(rules),
            "rows": lab_plan.digest(rows),
            "scores": scores,
            "bounds": torch.cat(bounds).unique(dim=0).tolist(),
            "seconds": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    print("verified", group, len(rows), len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("group", choices=plan.GROUPS)
    run(**vars(parser.parse_args()))
