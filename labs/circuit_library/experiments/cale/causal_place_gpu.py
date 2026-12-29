"""Route only the designated digit outputs of a first-digit key intervention."""

from functools import partial

import torch

from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_link_gpu as link
from experiments.cale import causal_notation_gpu as aligned
from experiments.cale import causal_place as p
from experiments.cale import causal_update_gpu as seq
from experiments.cale import causal_write_gpu as write
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def locate(tok, r):
    ids = st.encode(tok, r)
    altered = [
        "".join(str((int(c) + 1) % 10) if c.isdigit() else c for c in x)
        for x in r["options"]
    ]
    other = st.encode(tok, dict(r, options=altered))
    diff = [j for j, (a, b) in enumerate(zip(ids, other, strict=True)) if a != b]
    ans = {k: [] for k in (*p.CELLS, "point")}
    start = diff[0]
    check(
        [tok.decode([ids[i]]) for i in range(start - 3, start)]
        == [r.get("letters", "ABCD")[0], ")", " "],
        "wrong boundary",
    )
    for label, value, candidate in zip(
        r.get("letters", "ABCD"), r["options"], r["candidate"], strict=True
    ):
        pos = diff[0]
        check(tok.decode([ids[pos - 3]]).strip() == label, "wrong printed label")
        size = sum(c.isdigit() for c in value)
        check(size in (2, 3), "bad digit length")
        tags = iter(("first", "last") if size == 2 else ("first", "middle", "last"))
        for offset, char in enumerate(value):
            i = pos + offset
            check(tok.decode([ids[i]]) == char, "unexpected option tokenizer")
            if char.isdigit():
                check(diff.pop(0) == i, "digit token mismatch")
                ans[("pair_" if candidate else "other_") + next(tags)].append(i)
            else:
                check(char == ".", "bad punctuation")
                ans["point"].append(i)
    check(not diff, "unaccounted digits")
    return ids, start, ans


def batches(rows, lm, tok, phase, *, forms):
    blocks = []
    for j in range(0, len(rows), 8):
        r = rows[j : j + 8]
        check(
            [(x["form"], x["k"]) for x in r] == [(f, k) for f in forms for k in (1, 2)]
            and len({(x["lang"], x["block"]) for x in r}) == 1,
            "bad prompt order",
        )
        ids, start, sites = zip(*(locate(tok, x) for x in r), strict=True)
        size = max(map(len, ids))
        x = torch.tensor([s + [0] * (size - len(s)) for s in ids], device="cuda")
        masks = {k: torch.zeros_like(x, dtype=torch.bool) for k in sites[0]}
        for i, (s, at, loc) in enumerate(zip(ids, start, sites, strict=True)):
            if i % 2:
                check(
                    at == start[i - 1]
                    and loc == sites[i - 1]
                    and s[at:] == ids[i - 1][at:],
                    "misaligned pair",
                )
            for k, positions in loc.items():
                if positions:
                    masks[k][i, positions] = True
        h, kw = st.prepare(lm, x)
        blocks.append(
            {
                "x": x,
                "last": torch.tensor([len(s) - 1 for s in ids], device=x.device),
                "start": torch.tensor(start, device=x.device),
                "masks": masks,
                "ids": [a["id"] for a in r],
                "initial": h,
                "kw": kw,
            }
        )
    return rows, blocks


def scale_like(base, source, target):
    # Norm is measured after rounding and only on the two selected slots.
    def norm(x):
        return x.flatten(1).norm(dim=1)

    delta = source.float() - base.float()
    need = norm(target)
    size = norm(delta)
    check(size.min() > 0 and need.min() > 0, "absent change")
    scale = need / size
    best = source
    err = (size / need - 1).abs()
    for _ in range(4):
        x = (base.float() + delta * scale[:, None, None]).to(base.dtype)
        ratio = norm(x.float() - base.float()) / need
        e = (ratio - 1).abs()
        best = torch.where((e < err)[:, None, None], x, best)
        err = torch.minimum(e, err)
        scale = scale / ratio.clamp_min(0.1)
    check(err.max() < 0.03, "unmatched readout norm")
    return best, {
        "target": need.tolist(),
        "other": size.tolist(),
        "error": err.tolist(),
    }


def exchange(z, ctx, sets, site, *, log, arms=p.ARMS):
    mask, start, masks = ctx
    if site != "out":
        return seq.exchange(z, (mask, start), sets, site, arms=arms)
    data = link.parts(z, *mask.shape, arms)
    src = data["base"]
    check({30, 31}.issubset(sets["set"]) and src.shape[-1] == 4096, "invalid heads")
    gate = mask[..., None] & (torch.arange(4096, device=z.device) >= 3840)
    native = torch.where(gate, data["native"], src)
    data["native"] = native
    for k, m in masks.items():
        data[k] = torch.where(m[..., None], native, src)
    union = sum(masks[k].int() for k in p.CELLS)
    check(union.max() == 1 and not (union.bool() & masks["point"]).any(), "overlap")
    use = masks["pair_last"]
    alt = masks["other_last"]
    check((use.sum(1) == 2).all() and (alt.sum(1) == 2).all(), "unmatched counts")
    data["all_digits"] = torch.where(union[..., None].bool(), native, src)
    data["without"] = torch.where(use[..., None], src, data["all_digits"])
    replay = src
    for k in p.CELLS:
        replay = torch.where(masks[k][..., None], data[k], replay)
    data["restore"] = torch.where(use[..., None], data["pair_last"], data["without"])
    check(
        torch.equal(replay, data["all_digits"])
        and torch.equal(data["restore"], replay),
        "bad reconstruction",
    )

    def at(x, m):
        return x[..., 3840:][m].reshape(len(mask), 2, 256)

    edited, diag = scale_like(
        at(src, alt), at(native, alt), at(native, use).float() - at(src, use).float()
    )
    log.append(diag)
    data["scaled"] = src.clone()
    data["scaled"][..., 3840:][alt] = edited.flatten(0, 1)
    check(torch.equal(at(data["scaled"], alt), edited), "missing control")
    return torch.stack(list(data.values())).reshape_as(z)


def run(experiment=p):
    log = []
    runner.run(
        **link.parser(),
        experiment=experiment,
        intervention=partial(
            write.intervention,
            exchange=partial(exchange, log=log, arms=experiment.ARMS),
        ),
        prepare_region=lambda mask, b, tok: (mask, b["start"], b["masks"]),
        diagnostics=log,
        build_batches=partial(batches, forms=experiment.FORMS),
        launch=aligned.launch,
    )


if __name__ == "__main__":
    run()
