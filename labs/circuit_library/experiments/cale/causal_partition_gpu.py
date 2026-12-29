"""All coalitions of aligned token spans with independent replay checks."""

from contextlib import nullcontext
from itertools import pairwise
from unittest.mock import patch

import torch

from experiments.cale import causal_partition as p
from experiments.cale import causal_seam_gpu as seam
from experiments.cale import lab_plan
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def boundaries(tok, r):
    z = st.encode(tok, r)
    n = len(z)
    offsets = [23, 26, n - 56, n - 37, n - 13, n]
    text = [tok.decode(z[lo:hi]) for lo, hi in pairwise(offsets)]
    check(
        n == 92 + r["style"] // 2
        and text[0] == ("오른쪽" if r["style"] % 2 else "목록의 오른쪽")
        and text[1].startswith("에서 1번째")
        and text[1].endswith("\n")
        and text[2].startswith("목록: [")
        and text[2].endswith("]\n")
        and text[3].startswith("A) ")
        and text[3].endswith("\n")
        and text[4].startswith("Answer with one letter only."),
        "misaligned partition",
    )
    return z, offsets


def batches(rows, lm, tok, phase):
    blocks = []
    for j in range(0, len(rows), 4):
        group = rows[j : j + 4]
        check([r["style"] for r in group] == list(range(4)), "wrong quartet")
        with patch.object(lab_plan, "text", p.project.fit.factor.render):
            z, offsets = zip(*(boundaries(tok, r) for r in group), strict=True)
        for a, b in ((0, 1), (2, 3)):
            check(
                [i for i, (x, y) in enumerate(zip(z[a], z[b], strict=True)) if x != y]
                == [23, 24, 25],
                "changed non-cue token",
            )
        ids = [r["id"] for r in group]
        x = torch.tensor(
            [v + [0] * (max(map(len, z)) - len(v)) for v in z], device="cuda"
        )
        h, kw = st.prepare(lm, x)
        blocks.append(
            {
                "ids": ids,
                "x": x,
                "last": torch.tensor([len(v) - 1 for v in z], device=x.device),
                "kw": kw,
                "initial": h,
                "audit": {"ids": ids, "offsets": list(offsets)},
            }
        )
    return rows, blocks


def variants(h, diag):
    idx = torch.arange(len(h), device=h.device)
    other = h[idx ^ 1]
    check(torch.equal(h[:, :23], other[:, :23]), "changed prefix")
    edges = torch.tensor(diag["offsets"], device=h.device)
    pos = torch.arange(h.shape[1], device=h.device)[None, :]
    bits = torch.zeros(h.shape[:2], device=h.device, dtype=torch.long)
    data = {"base": h, "noop": h}
    for i, s in enumerate(p.REGIONS):
        lo, hi = edges[:, i : i + 1], edges[:, i + 1 : i + 2]
        mask = (pos >= lo) & (pos < hi)
        bits[mask] = 1 << i
        # Endings differ in length; match perturbations inside each pair.
        ctrl = h.clone()
        errors = []
        for start in (0, 2):
            x = idx[start : start + 2, None]
            at = mask[start].nonzero().view(1, -1)
            z, e = seam.controls(h, other, x, at)
            ctrl[x, at] = z[x, at]
            errors.extend(e)
        diag[s] = errors
        data["control_" + s] = ctrl

    def put(base, donor, code):
        out = base.clone()
        mask = (bits & code) != 0
        out[mask] = donor[mask]
        return out

    for code in range(1, 16):
        data[f"mix_{code}"] = put(h, other, code)
    data["whole"] = put(h, other, 31)
    data["last"] = put(h, other, 16)
    data["restore"] = put(data["whole"], h, 31)
    valid = pos < edges[:, -1:]
    check(
        torch.equal(data["whole"][valid], other[valid])
        and torch.equal(data["last"][valid], data["mix_15"][idx ^ 1][valid])
        and torch.equal(data["restore"], h),
        "complement mismatch",
    )
    return torch.cat([data[k] for k in p.ARMS])


def launch(h, b, lm, names):
    x = b["x"].repeat(len(names), 1)
    return {
        "x": x,
        "kw": st.prepare(lm, x)[1],
        "h": variants(h, b["audit"]),
        "mask": None,
    }


def run(args):
    log = []

    def record(attn, b, sets):
        log.append(b["audit"])
        return nullcontext()

    seam.gpu.gate.run(
        **args,
        experiment=p,
        build_batches=batches,
        launch=launch,
        prepare_region=lambda mask, b, tok: b,
        intervention=record,
        diagnostics=log,
    )


if __name__ == "__main__":
    run(seam.gpu.link.parser())
