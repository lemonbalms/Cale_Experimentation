"""Transfer a space activation across prompts of different token lengths."""

from functools import partial

import torch

from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_link_gpu as link
from experiments.cale import causal_notation as p
from experiments.cale import causal_write_gpu as write_gpu
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def boundary(tok, row):
    ids = st.encode(tok, row)
    other = [
        str((int(x) // 10 % 9 + 1) * 10 + (int(x) + 1) % 10) for x in row["options"]
    ]
    shifted = st.encode(tok, dict(row, options=other))
    indices = [i for i, (a, b) in enumerate(zip(ids, shifted, strict=True)) if a != b]
    check(
        len(indices) == 8
        and [tok.decode([ids[j]]) for j in range(indices[0] - 3, indices[0])]
        == ["A", ")", " "],
        "unknown option boundary",
    )
    return ids, indices[0]


def batches(rows, lm, tok, phase, *, forms=p.FORMS):
    groups = []
    for i in range(0, len(rows), 8):
        items = rows[i : i + 8]
        check(
            [(r["form"], r["k"]) for r in items]
            == [(f, k) for f in forms for k in (1, 2)]
            and len({(r["block"], r["lang"], tuple(r["options"])) for r in items}) == 1,
            "mismatched group",
        )
        seq, start = zip(*(boundary(tok, r) for r in items), strict=True)
        length = max(map(len, seq))
        x = torch.tensor([s + [0] * (length - len(s)) for s in seq], device="cuda")
        pos = torch.tensor(start, device=x.device)
        last = torch.tensor([len(s) - 1 for s in seq], device=x.device)
        suffixes = {tuple(s[j:]) for s, j in zip(seq, start, strict=True)}
        check(len(suffixes) == 1 and (pos + 3 < last).all(), "unaligned suffixes")
        h, kw = st.prepare(lm, x)
        groups.append(
            {
                "x": x,
                "last": last,
                "start": pos,
                "initial": h,
                "kw": kw,
                "ids": [r["id"] for r in items],
            }
        )
    return rows, groups


def launch(h, b, lm, names):
    x = b["x"].repeat(len(names), 1)
    positions = torch.arange(x.shape[1], device=x.device)[None, :]
    mask = (positions >= b["start"][:, None]) & (positions <= b["last"][:, None])
    return {
        "x": x,
        "kw": st.prepare(lm, x)[1],
        "h": torch.cat([h] * len(names)),
        "mask": mask,
    }


def swap_space(src, start, donor):
    ids = torch.arange(len(start), device=src.device)
    out = src.clone()
    out[ids, start - 1] = src[donor, start[donor] - 1]
    return out


def exchange(z, context, sets, site, *, log):
    mask, start = context
    n, t = mask.shape
    data = link.parts(z, n, t, p.ARMS)
    src = data["base"]
    if site in ("q", "v", "b", "g"):
        return torch.cat([src] * len(p.ARMS)).reshape_as(z)
    if site == "out":
        heads = torch.zeros(32, dtype=torch.bool, device=z.device)
        heads[sets["set"]] = True
        region = mask[..., None] & heads.repeat_interleave(128)
    if site == "k":
        check(z.shape[2:] == (16, 128), "unknown key layout")
        at = torch.arange(t, device=z.device)[None, :] == start[:, None]
        single = at[..., None] & (torch.arange(2048, device=z.device) >= 15 * 128)
    result = []
    ids = torch.arange(n, device=z.device)
    for name, v in data.items():
        if name not in ("base", "noop"):
            if site == "in":
                if name == "rotate":
                    donor = ids ^ 1
                else:
                    mode, form = name.split("_")
                    donor = 2 * p.FORMS.index(form) + ((ids % 2) ^ int(mode == "flip"))
                v = swap_space(src, start, donor)
            elif site == "out":
                v = torch.where(region, v, src)
            elif site == "k" and name == "rotate":
                alt, errors = link.rotated(
                    src[single].reshape(n, 128), v[single].reshape(n, 128)
                )
                log.extend(errors)
                v = src.clone()
                v[single] = alt.flatten()
            else:
                v = torch.where(single, v, src)
        result.append(v)
    return torch.stack(result).reshape_as(z)


if __name__ == "__main__":
    log = []
    runner.run(
        **link.parser(),
        experiment=p,
        intervention=partial(
            write_gpu.intervention, exchange=partial(exchange, log=log)
        ),
        prepare_region=lambda mask, b, tok: (mask, b["start"]),
        diagnostics=log,
        build_batches=batches,
        launch=launch,
    )
