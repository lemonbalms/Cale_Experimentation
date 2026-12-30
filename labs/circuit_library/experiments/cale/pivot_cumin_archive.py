"""Compare three private archives with the original checkpoint and measure BF16 closure."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.cale import pivot_cumin as p
from experiments.cale import pivot_mint_gpu as m
from experiments.cale import preflight
from experiments.cale.causal_stats import check
from experiments.cale.pivot_clove_archive import mismatch


def main(source, private):
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    checked = 0
    for depth, file, heads in [(36, "early", (21, 22, 23)), (38, "blocks", (4, 5, 6))]:
        weight = m.g.port.pack_model.tensor(
            source, index, f"{preflight.PREFIX}{depth}.linear_attn.out_proj.weight"
        )
        for j in range(3):
            saved = load_file(str(private / f"{file}-{j}.safetensors"))
            check(set(saved) == set(map(str, heads)), "head coverage")
            for head in heads:
                block = saved[str(head)]
                check(
                    block.dtype == weight.dtype == torch.bfloat16
                    and weight[:, m.columns(head)].equal(block),
                    "original block",
                )
                checked += 1
    x = weight[:, m.columns(5)].contiguous()
    edits = m.blocks(x, m.arrow.directions(p.ROOT)[0])
    for j in range(3):
        record = preflight.read(p.ROOT / f"pivot-561/cumin-{j}.json")["blocks"]
        check(
            record["originals"]["5"] == m.digest(x)
            and all(
                record["patches"][name] == m.digest(edits[name])
                for name in ("keep", "drop")
            ),
            "same component bytes",
        )
    late = m.g.port.pack_model.tensor(
        source, index, f"{preflight.PREFIX}39.mlp.shared_expert.down_proj.weight"
    )
    for j in range(3):
        saved = load_file(str(private / f"late-{j}.safetensors"))
        check(set(saved) == set(map(str, p.CHANNELS)), "selected columns")
        for k in p.CHANNELS:
            v = saved[str(k)]
            check(
                v.dtype == late.dtype == torch.bfloat16 and v.equal(late[:, k]),
                "actual column",
            )
            checked += 1
    return {"checked": checked, **mismatch(x, edits["keep"], edits["drop"])}


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), allow_nan=False))
