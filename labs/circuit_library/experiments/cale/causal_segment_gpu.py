"""Verify identical full decoded prompts before running any activation exchange."""

from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import causal_project_gpu as gpu
from experiments.cale import causal_segment as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def encode(tok, row, *, standard, records):
    ids = standard(tok, row)

    def codes(tokens):
        values = [tok.encode(s, add_special_tokens=False) for s in tokens]
        check(
            all(
                len(v) == 1 and tok.decode(v) == s
                for s, v in zip(tokens, values, strict=True)
            ),
            "unknown piece",
        )
        return [v[0] for v in values]

    source = codes(p.pieces(row["left"], "native"))
    modified = codes(row["pieces"])
    found = [i for i in range(len(ids)) if ids[i : i + len(source)] == source]
    check(len(found) == 1, "missing segment")
    i = found[0]
    result = ids[:i] + modified + ids[i + len(source) :]
    check(
        tok.decode(result).encode() == tok.decode(ids).encode(),
        "different user-visible text",
    )
    if row["id"] not in records:
        records[row["id"]] = [i, modified, len(ids), len(result)]
    return result


def batches(rows, lm, tok, phase):
    records = {}
    with patch.object(
        st, "encode", partial(encode, standard=st.encode, records=records)
    ):
        rows, blocks = gpu.factor.batches(rows, lm, tok, phase)
    for b in blocks:
        b["audit"] = [records[j] for j in b["ids"]]
        for k in ("start", "last"):
            v = b[k]
            check(
                (v[:2] == v[0]).all() and (v[2:] == v[0] + 1).all(),
                "bad downstream positions",
            )
        check(
            torch.equal(b["x"][2::2, -16:], b["x"][2, -16:].expand(3, -1)),
            "unaligned suffix",
        )
    return rows, blocks


def exchange(x, unused, basis, rand, info):
    return transfer(x, basis, rand, info, [2, 3, 4, 5, 2, 3, 2, 3])


def transfer(x, basis, rand, info, indices):
    raw = x.double()
    donor = raw[indices]
    diff = donor - raw
    axis = ((diff @ basis[0])[..., None]) * basis[0]
    rest = diff - axis
    y = (raw + axis).to(x.dtype)
    random, errors = gpu.matched(x, axis.norm(dim=2, keepdim=True) * rand, y)
    rebuilt = raw + (axis + rest)
    tiny = rebuilt.abs() <= 32 * torch.finfo(torch.float64).eps * (
        raw.abs() + axis.abs() + rest.abs()
    )
    restored = rebuilt.masked_fill(tiny, 0).to(x.dtype)
    check(torch.equal(restored, donor), "failed reconstruction")
    check(
        torch.equal(raw[indices[0]], donor[0])
        and (diff.flatten(1).norm(dim=1) > 0).all(),
        "empty exchange",
    )
    return {
        "full": donor.to(x.dtype),
        "axis": y,
        "random": random,
        "remainder": (raw + rest).to(x.dtype),
        "restore": restored,
    }, {
        **info,
        "signal": (raw @ basis[0]).tolist(),
        "errors": errors,
        "norms": (y.double() - raw).flatten(1).norm(dim=1).tolist(),
    }


def run(args, experiment=p, operation=exchange, build=batches):
    context = gpu.context(args["out"].parent, experiment, 4)
    log = []

    def prepare(mask, b, tok):
        _, _, params = context(mask, b, tok)
        return (
            mask,
            b,
            (*params, {"audit": b.get("audit"), "starts": b["start"].tolist()}),
        )

    gpu.gate.run(
        **args,
        experiment=experiment,
        intervention=partial(
            gpu.intervene,
            log=log,
            experiment=experiment,
            operation=operation,
            relative=True,
        ),
        prepare_region=prepare,
        diagnostics=log,
        build_batches=build,
        launch=gpu.aligned.launch,
    )


if __name__ == "__main__":
    run(gpu.link.parser())
