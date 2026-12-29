"""Verify the two isolated input tokens and preserve the true last position."""

from unittest.mock import patch

import torch

from experiments.cale import causal_compass as p
from experiments.cale import causal_roleprobe_gpu as prior
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

base = prior.base
st = prior.st


def quartet(group, z, tok):
    n = len(z[0])
    check(
        [(r["left"], r["k"]) for r in group]
        == [(side, k) for side in (False, True) for k in (1, 4)],
        "quartet",
    )
    direction = prior.differences(z[0], z[2])
    rank = prior.differences(z[0], z[1])
    check(
        len(direction) == len(rank) == 1 and direction[0] < rank[0] < n - 56,
        "direction or rank",
    )
    for i, (r, v) in enumerate(zip(group, z, strict=True)):
        check(
            prior.differences(v, z[i ^ 1]) == rank
            and prior.differences(v, z[i ^ 2]) == direction
            and tok.decode([v[direction[0]]]).strip()
            == ("왼쪽" if r["left"] else "오른쪽")
            and tok.decode([v[rank[0]]]) == str(r["k"])
            and tok.decode(v[n - 56 : n - 37])
            == "목록: [" + ", ".join(r["list"]) + "]\n",
            "input isolation",
        )
        prior.site.verify_tokens(
            [tok.decode([t]) for t in v[n - 37 : n - 13]], r["options"]
        )
    return [direction[0], rank[0], n - 56, n - 37, n - 13, n]


def batches(rows, lm, tok, phase, size=p.BATCH):
    blocks = []
    with patch.object(lab_plan, "text", p.project.fit.factor.render):
        for j in range(0, len(rows), size):
            group = rows[j : j + size]
            z = [st.encode(tok, r) for r in group]
            edges = []
            for i in range(0, len(z), 4):
                edges.extend([quartet(group[i : i + 4], z[i : i + 4], tok)] * 4)
            longest = max(map(len, z))
            b = prior.assemble(
                group, [v + [0] * (longest - len(v)) for v in z], edges[0], lm
            )
            b["audit"]["offsets"] = edges
            b["last"] = torch.tensor([len(v) - 1 for v in z], device=b["x"].device)
            blocks.append(b)
    return rows, blocks


if __name__ == "__main__":
    base.run(
        base.line.gpu.link.parser(), p, prior.no_change, prior.launch, build=batches
    )
