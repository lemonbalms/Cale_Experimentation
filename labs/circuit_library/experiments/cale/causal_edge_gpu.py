"""Boundary-restricted causal convolution with exact state and distant-source controls."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.cale import causal_edge as p
from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_write_gpu as write_gpu
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check


def prepare_region(mask, orig, tok):
    start = orig["spans"][:, 4].to(mask.device)
    rel = torch.arange(mask.shape[1], device=mask.device)[None, :] - start[:, None]
    check(torch.equal(mask, rel >= 0) and (start >= 3).all(), "wrong boundary")
    for i, name in enumerate(orig["ids"]):
        letter = name.split("-")[1]
        seq = orig["x"][i][(rel[i] >= -3) & (rel[i] < 0)].tolist()
        check(
            [tok.decode([z]) for z in seq] == [letter, ")", " "],
            "unexpected label layout",
        )
    return mask, rel


def exchange(z, context, sets, site):
    mask, rel = context
    n, t = mask.shape
    check(z.shape[:2] == (len(p.ARMS) * n, t), "scan shape")
    data = dict(zip(p.ARMS, z.reshape(len(p.ARMS), n, t, -1).unbind(), strict=True))
    if site == "out":
        use = torch.zeros(32, dtype=torch.bool, device=z.device)
        use[sets["set"]] = True
        region = mask[..., None] & use.repeat_interleave(128)
    edge = (rel >= -3) & (rel < 0)
    selected = {
        "joint": ~mask,
        "all": ~mask,
        "far": rel < -3,
        "letter": rel == -3,
        "close": rel == -2,
        "space": rel == -1,
    }
    result = []
    for name, v in data.items():
        if name == "record" or "-" in name:
            if name == "record":
                src, donor, part = data["base"], data["ignored"], "edge"
            else:
                verb, part = name.split("-")
                src = data["question" if verb == "hold" else "base"]
                donor = data["base" if verb == "hold" else "question"]
            if site == "in":
                v = torch.where(selected.get(part, edge)[..., None], donor, src)
            elif site == "out":
                v = torch.where(region, v, src)
            elif part != "joint":
                if part in ("q", "k", "v", "kv") and site not in part:
                    v = src
                else:
                    v = torch.where(mask[..., None], v, src)
                    check(
                        torch.equal(v, torch.where((rel >= 3)[..., None], src, v)),
                        "convolution exceeded range",
                    )
        result.append(v)
    return torch.stack(result).reshape_as(z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("shard", choices=p.weight.order.SHARDS)
    standard = lab_plan.text

    def render(row):
        return p.text(row) if row.get("id", "").startswith("edge-") else standard(row)

    with patch.object(lab_plan, "text", render):
        runner.run(
            **vars(parser.parse_args()),
            experiment=p,
            intervention=partial(write_gpu.intervention, exchange=exchange),
            prepare_region=prepare_region,
        )
