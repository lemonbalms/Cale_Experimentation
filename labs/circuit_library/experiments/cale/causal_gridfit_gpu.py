"""Save all four precommitted average contrasts, not individual activations."""

import time
from unittest.mock import patch

import torch

from experiments.cale import causal_gridfit as p
from experiments.cale import causal_gridfit_report as report
from experiments.cale import causal_link_gpu as link
from experiments.cale import causal_suffix_gpu as cue
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def verify(tok, seed):
    data = p.fresh(seed)
    with patch.object(lab_plan, "text", p.project.fit.factor.render):
        ids = [st.encode(tok, r) for r in data]
    p.validate_ids(data, ids, seed)
    return {r["id"]: v for r, v in zip(data, ids, strict=True)}


@torch.inference_mode()
def run(out, packed, source, shard):
    torch.set_num_threads(2)
    path = out / f"part-{shard}.json"
    check(
        not path.exists()
        and preflight.read(out / "rules.json") == p.contract()
        and lab_plan.digest(p.contract()) == report.FROZEN,
        "wrong destination or protocol",
    )
    rows = [r for r in p.rows() if r["block"] % 3 == int(shard)]
    lm, head, tok = st.load_trunk(packed)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    rows, blocks = cue.batches(rows, lm, tok, "fit", p.BATCH)
    expected = verify(tok, p.SEED)
    states = st.batch_state(blocks, ["base"])
    start = time.monotonic()
    for i, layer in enumerate(lm.layers):
        if i == 20:
            break
        layer.mlp.experts = st.raw_experts(source, index, i)
        st.iterate(lm, head, layer, i, blocks, states, "base", None, {})
        st.release(layer)
        st.progress(i, start)
    values = []
    used = []
    for batch, h in zip(blocks, states["base"], strict=True):
        x, at = cue.base.line.positions(batch["audit"], h.device, 2, 43)
        v = h[x, at].flatten(2)
        check(h.dtype == torch.bfloat16 and len(h) == 8, "wrong shape or precision")
        check(
            batch["x"].tolist() == [expected[k] for k in batch["ids"]],
            "unexpected token ids",
        )
        values.append(v[4:].double() - v[:4].double())
        used.extend(batch["ids"])
    check(len(values) == 32 and used == [r["id"] for r in rows], "fit alignment")
    v = torch.stack(values).sum(0).numpy()
    full.dump(
        path,
        {
            "rules": report.FROZEN,
            "rows": lab_plan.digest(rows),
            "used": used,
            "sums": [report.prior.pack(u) for u in v],
            "tokens": p.HASHES[p.SEED],
            "digest": report.prior.digest(v),
        },
    )
    print("verified", shard, len(rows), flush=True)


if __name__ == "__main__":
    run(**link.parser())
