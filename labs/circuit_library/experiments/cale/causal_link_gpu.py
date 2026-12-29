"""Directly intervene on space-derived keys and their matched control directions."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from experiments.cale import causal_edge_gpu as edge_gpu
from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_link as p
from experiments.cale import causal_write_gpu as write_gpu
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check


def rotated(src, target):
    """Match a per-head angular step in a direction perpendicular to its tangent."""
    a, b = normalize(src.float(), dim=-1), normalize(target.float(), dim=-1)
    cosine = (a * b).sum(-1, keepdim=True)
    tangent = b - a * cosine
    length = tangent.norm(dim=-1, keepdim=True)
    v = normalize(tangent, dim=-1)
    u = v.roll(17, -1)
    u = normalize(
        u - (u * a).sum(-1, keepdim=True) * a - (u * v).sum(-1, keepdim=True) * v,
        dim=-1,
    )
    out = ((a * cosine + u * length) * target.float().norm(dim=-1, keepdim=True)).to(
        src.dtype
    )
    out = torch.where(length > 1.0e-6, out, src)
    delta = (b - a).flatten(1).norm(dim=1)
    control = (normalize(out.float(), dim=-1) - a).flatten(1).norm(dim=1)
    error = (control / delta - 1).abs()
    check(
        torch.isfinite(error).all() and error.max() < 0.05, "unmatched angular control"
    )
    return out, error.tolist()


def parts(z, n, t, names):
    check(z.shape[:2] == (len(names) * n, t), "unexpected scan shape")
    return dict(zip(names, z.reshape(len(names), n, t, -1).unbind(), strict=True))


def key_control(src, hybrid, rel, log):
    n, _t = rel.shape
    at = (rel >= 0) & (rel < 3)

    def select(z):
        return z[at].reshape(n, 3, 16, 128)[:, :, 13:16]

    alt, errors = rotated(select(src), select(hybrid))
    log.extend(errors)
    result = src.clone()
    pick = result[at].reshape(n, 3, 16, 128)
    pick[:, :, 13:16] = alt
    result[at] = pick.flatten(2).reshape(-1, 2048)
    return result


def exchange(z, context, sets, site, *, log):
    mask, rel = context
    n, t = mask.shape
    data = parts(z, n, t, p.ARMS)
    if site == "out":
        keep = torch.zeros(32, dtype=torch.bool, device=z.device)
        keep[sets["set"]] = True
        region = mask[..., None] & keep.repeat_interleave(128)
    if site == "k":
        check(
            z.shape[2:] == (16, 128)
            and sorted({h // 2 for h in sets["set"]}) == list(p.KEYS),
            "key grouping",
        )
        index = torch.arange(16, device=z.device).repeat_interleave(128)
        keys = ((rel >= 0) & (rel < 3))[..., None] & (index >= 13)
    result = []
    for name, v in data.items():
        if "-" in name:
            verb, part = name.split("-")
            hold = verb == "hold"
            src = data["question" if hold else "base"]
            donor = data["base" if hold else "question"]
            if site == "in":
                if part == "record":
                    donor = data["double" if hold else "ignored"]
                v = torch.where((rel == -1)[..., None], donor, src)
            elif site == "out":
                v = torch.where(region, v, src)
            else:
                local = torch.where(mask[..., None], v, src)
                if part == "space":
                    check(
                        torch.equal(
                            local, torch.where((rel >= 3)[..., None], src, local)
                        ),
                        "outside convolution",
                    )
                if site != "k":
                    v = local if part in ("space", "stop", "repair") else src
                elif part == "space":
                    v = local
                elif part == "stop":
                    v = torch.where(keys, src, local)
                elif part == "repair":
                    stopped = torch.where(keys, src, local)
                    v = torch.where(keys, data[verb + "-key"], stopped)
                    check(torch.equal(v, local), "key repair")
                elif part == "rotate":
                    v = key_control(src, local, rel, log)
                else:
                    region = keys
                    if part in ("first", "second", "third"):
                        region = (
                            keys
                            & (rel == ("first", "second", "third").index(part))[
                                ..., None
                            ]
                        )
                    elif part in ("lead", "rest"):
                        region = keys & (
                            (index == 15) if part == "lead" else (index < 15)
                        )
                    v = torch.where(region, local, src)
        result.append(v)
    return torch.stack(result).reshape_as(z)


def parser():
    args = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        args.add_argument(k, type=Path)
    args.add_argument("shard", choices=p.weight.order.SHARDS)
    return vars(args.parse_args())


if __name__ == "__main__":
    standard = lab_plan.text

    def render(row):
        return (
            p.edge.text(row) if row.get("id", "").startswith("link-") else standard(row)
        )

    log = []
    with patch.object(lab_plan, "text", render):
        runner.run(
            **parser(),
            experiment=p,
            intervention=partial(
                write_gpu.intervention, exchange=partial(exchange, log=log)
            ),
            prepare_region=edge_gpu.prepare_region,
            diagnostics=log,
        )
