"""Position and language factorial, with same-site counterfactuals in one MoE batch."""

import argparse
import time
from pathlib import Path

import torch

from experiments.cale import causal_bridge_gpu as bridge
from experiments.cale import causal_order as p
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check

ALIGN = "0d4c461528b96fe10bd6a2d66d66563d735fdff72c3d00b53df2b1172011b6ac"


def prepare(rows, lm, tok, shard):
    aligned = p.locate(rows, lambda r: st.encode(tok, r))
    check(lab_plan.digest(aligned) == ALIGN, "token boundaries changed")
    rows = [r for r in rows if r["block"] % len(p.SHARDS) == int(shard)]
    public = [{k: r[k] for k in ("id", "question", "options")} for r in rows]
    batches = list(st.blocks(lm, tok, public, 8))
    for b in batches:
        spans = []
        for j in range(0, len(b["ids"]), 4):
            q = aligned[b["ids"][j]]
            check(
                q["ids"] == b["ids"][j : j + 4]
                and b["last"][j : j + 4].tolist() == [q["length"] - 1] * 4,
                "misaligned",
            )
            spans.extend([q["bounds"]] * 4)
        b["spans"] = torch.tensor(spans)
    return rows, batches


def sites(spans, length):
    at = torch.arange(length)[None, :]
    ignored, point, left, right, option = [v[:, None] for v in spans.T]
    question = (at > point) & (at < option)
    digits = question & (at >= left) & (at <= right)
    check((ignored < point).all() and (right < option).all(), "bad markers")
    return {
        "question": question,
        "list": digits,
        "rest": question & ~digits,
        "digit": at == point,
    }


def start(h, spans):
    masks = sites(spans, h.shape[1])
    idx = torch.arange(len(h))
    check(
        torch.equal(
            h[~(masks["digit"].cumsum(1) > 0)],
            h[idx ^ 1][~(masks["digit"].cumsum(1) > 0)],
        ),
        "prefix changed",
    )
    data = {"base": h}
    for arm in p.ARMS[1:-2]:
        side = 2 if arm.startswith("ignored") else 1
        key = arm.removeprefix("ignored_") if arm != "ignored" else "question"
        data[arm] = bridge.merge(h, h[idx ^ side], masks[key])
    data["hold"] = data["question"]
    data["send"] = data["base"]
    return data


@torch.inference_mode()
def run(out, packed, source, shard):
    clock = time.monotonic()
    rules = p.contract()
    path = out / f"part-{shard}.json"
    check(
        preflight.read(out / "rules.json") == rules and not path.exists(),
        "invalid output",
    )
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    rows, batches = prepare(p.items(), lm, tok, shard)
    joint = []
    masks = []
    for b in batches:
        x = b["x"].repeat((len(p.ARMS), 1))
        joint.append({"x": x, "kw": st.prepare(lm, x)[1]})
        masks.append(bridge.regions(b["spans"][:, 4], b["last"].cpu(), x.shape[1]))
    state = st.batch_state(batches, ["base"])
    scores = {k: {} for k in p.ARMS}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if 20 <= i <= 27:
            for j, b in enumerate(joint):
                bridge.intervene(layer, b, state, j, masks[j].cuda(), branches=p.ARMS)
                bridge.stitch(state, j, masks[j])
        elif i > 27:
            for j, (b, raw) in enumerate(zip(joint, batches, strict=True)):
                h = torch.cat([state[k][j] for k in p.ARMS])
                groups = st.forward(layer, b, h).chunk(len(p.ARMS))
                for k, result in zip(p.ARMS, groups, strict=True):
                    if i == 39:
                        scores[k].update(st.decode(lm, head, result, raw))
                        state[k][j] = None
                    else:
                        state[k][j] = result.cpu()
                del h, groups, result
        else:
            for k in state:
                st.iterate(lm, head, layer, i, batches, state, k, None, scores)
        if 20 <= i < 39:
            for j, b in enumerate(batches):
                before = b["spans"][:, 3] < b["spans"][:, 1]
                for a, c in (
                    ("base", "list"),
                    ("base", "ignored_list"),
                    ("question", "rest"),
                    ("ignored", "ignored_rest"),
                ):
                    check(
                        torch.equal(state[a][j][before], state[c][j][before]),
                        f"no-op failed at layer {i}",
                    )
        if i == 19:
            blocks = [
                start(h, b["spans"])
                for h, b in zip(state["base"], batches, strict=True)
            ]
            state = {k: [v[k] for v in blocks] for k in p.ARMS}
            del blocks
        st.release(layer)
        st.progress(i, clock)
    st.check_result(scores, rows)
    full.dump(
        path,
        {
            "rows": lab_plan.digest(rows),
            "rules": lab_plan.digest(rules),
            "align": ALIGN,
            "joint_through": 39,
            "scores": scores,
            "peak": torch.cuda.max_memory_allocated(),
            "seconds": time.monotonic() - clock,
        },
    )
    print("verified", shard, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("shard", choices=p.SHARDS)
    run(**vars(parser.parse_args()))
