"""Use the actual tokenizer to check matched octets before any patching."""

from functools import partial
from unittest.mock import patch

from experiments.cale import causal_compass_gpu as prior
from experiments.cale import causal_suffix as p
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

base = prior.base


def validate(group, z, tok):
    check(len(z) == len(group) == 8, "incomplete pair")
    form = group[0]["form"]
    at = 26 + int(form == "edge")
    for i, (r, ids) in enumerate(zip(group, z, strict=True)):
        other = group[i ^ 4]
        check(
            r["form"] == form
            and r["suffix"] == i // 4
            and len(ids) == 92 + r["style"] // 2 + int(form == "edge")
            and prior.prior.differences(ids, z[i ^ 4]) == [at]
            and tok.decode([ids[at]]) == p.SUFFIXES[i // 4]
            and all(
                r[k] == other[k]
                for k in (
                    "block",
                    "style",
                    "list",
                    "options",
                    "left",
                    "k",
                    "gold",
                    "mirror",
                )
            ),
            "unmatched particle",
        )
    return at


def batches(rows, lm, tok, phase, size):
    check(size % 8 == 0 and len(rows) % size == 0, "batch size")
    data, blocks = prior.batches(rows, lm, tok, phase, size=size)
    with patch.object(lab_plan, "text", p.project.fit.factor.render):
        for i, b in enumerate(blocks):
            group = rows[i * size : (i + 1) * size]
            audit = b["audit"]
            z = [prior.st.encode(tok, r) for r in group]
            check(
                all(
                    ids == pad[: len(ids)]
                    for ids, pad in zip(z, b["x"].tolist(), strict=True)
                ),
                "encoding drift",
            )
            audit["particle"] = [
                validate(group[j : j + 8], z[j : j + 8], tok) for j in range(0, size, 8)
            ]
    return data, blocks


if __name__ == "__main__":
    base.run(
        base.line.gpu.link.parser(),
        p,
        prior.prior.no_change,
        prior.prior.launch,
        build=partial(batches, size=p.BATCH),
    )
