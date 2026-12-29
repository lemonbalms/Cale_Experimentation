"""Verify rank and prefix tokenization in quartets before the untouched forward."""

from contextlib import nullcontext
from unittest.mock import patch

import torch

from experiments.cale import causal_conduit_gpu as base
from experiments.cale import causal_headsite_gpu as site
from experiments.cale import causal_roleprobe as p
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

st = base.layout.st


def differences(a, b):
    return [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]


def validate(group, z, tok):
    n = len(z[0])
    e = group[0]["style"] // 2
    check(
        n == 92 + e
        and [(r["style"], r["k"]) for r in group]
        == [(2 * e + i, k) for i in (0, 1) for k in p.RANKS],
        "quartet",
    )
    offsets = [23, 26, n - 56, n - 37, n - 13, n]
    for j, (r, ids) in enumerate(zip(group, z, strict=True)):
        check(
            differences(ids, z[j ^ 1]) == [28]
            and differences(ids, z[j ^ 2]) == [23, 24, 25],
            "uncontrolled change",
        )
        check(
            tok.decode([ids[28]]) == str(r["k"])
            and tok.decode(ids[23:26]) == ("목록의 오른쪽" if j < 2 else "오른쪽")
            and tok.decode(ids[n - 56 : n - 37])
            == "목록: [" + ", ".join(r["list"]) + "]\n",
            "token identity",
        )
        site.verify_tokens(
            [tok.decode([v]) for v in ids[n - 37 : n - 13]], r["options"]
        )
    return offsets


def assemble(group, z, offsets, lm):
    ids = [r["id"] for r in group]
    x = torch.tensor(z, device="cuda")
    h, kw = st.prepare(lm, x)
    return {
        "ids": ids,
        "x": x,
        "last": torch.full((len(x),), x.size(1) - 1, device=x.device),
        "kw": kw,
        "initial": h,
        "audit": {
            "ids": ids,
            "offsets": [offsets] * len(ids),
            "endpoints": [
                [r["options"].index(r["list"][i]) for i in (0, -1)] for r in group
            ],
        },
    }


def batches(rows, lm, tok, phase):
    blocks = []
    with patch.object(lab_plan, "text", p.project.fit.factor.render):
        for j in range(0, len(rows), 4):
            group = rows[j : j + 4]
            z = [st.encode(tok, r) for r in group]
            blocks.append(assemble(group, z, validate(group, z, tok), lm))
    return rows, blocks


def launch(h, b, lm, names):
    ids = b["x"].repeat(len(names), 1)
    return {
        "h": torch.cat([h] * len(names)),
        "x": ids,
        "kw": st.prepare(lm, ids)[1],
        "mask": None,
    }


def no_change(layer, i, b, *, log):
    if i == 20:
        log.append(b["audit"])
    return nullcontext()


if __name__ == "__main__":
    base.run(base.line.gpu.link.parser(), p, no_change, launch, build=batches)
