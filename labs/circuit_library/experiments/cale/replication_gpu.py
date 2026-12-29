"""Score the frozen panel with identical row groups and BF16 math across arms."""

import argparse
import os
import time
from pathlib import Path

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as stream
from experiments.cale import replication as rep


@torch.inference_mode()
def run(root, packed, source, shard):
    rows, masks, signature = rep.load(root)
    if signature != rep.TRIAL:
        raise ValueError("wrong trial signature")
    score(root, packed, source, shard, rows, masks, signature, rep.NAMES)


@torch.inference_mode()
def score(root, packed, source, shard, rows, masks, signature, arms, *, state_gib=16):
    start = time.monotonic()
    if preflight.read(packed / "packed.json")["mask"] != "55-blend":
        raise ValueError("wrong parent")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    inputs = [
        {k: r[k] for k in ("id", "question", "options")}
        for r in rows[shard :: rep.RULES["shards"]]
    ]
    lm, head, tok = stream.load_trunk(packed)
    batches = list(stream.blocks(lm, tok, inputs, rep.RULES["batch"]))
    order = [b["ids"] for b in batches]
    size = sum(b["initial"].nbytes for b in batches)
    cap = min(len(arms), int(state_gib * 2**30 // size))
    if cap < 1:
        raise RuntimeError("too much intermediate state")
    print(
        "frozen",
        signature,
        "shard",
        shard,
        "questions",
        len(inputs),
        "batches",
        len(order),
        "state MiB/arm",
        round(size / 2**20, 1),
        "group size",
        cap,
        flush=True,
    )
    for j in range(0, len(arms), cap):
        names = arms[j : j + cap]
        out = root / f"part-{shard}-{j}.json"
        if out.exists():
            prior = preflight.read(out)
            if (
                prior["plan"] != signature
                or prior["batches"] != order
                or set(prior["scores"]) != set(names)
            ):
                raise ValueError("different run")
            stream.check_result(prior["scores"], inputs)
            continue
        results = {n: {} for n in names}
        state = stream.batch_state(batches, names)
        print("start", names[0], names[-1], flush=True)
        for i, layer in enumerate(lm.layers):
            layer.mlp.experts = stream.raw_experts(source, index, i)
            try:
                for name in names:
                    mask = (
                        None
                        if name == "original"
                        else torch.as_tensor(masks[name][i], device="cuda")
                    )
                    stream.iterate(
                        lm, head, layer, i, batches, state, name, mask, results
                    )
            finally:
                stream.release(layer)
            stream.progress(i, start)
        stream.check_result(results, inputs)
        full.dump(
            out,
            {
                "shard": shard,
                "plan": signature,
                "scores": results,
                "batches": order,
                "seconds": time.monotonic() - start,
                "peak": torch.cuda.max_memory_allocated(),
            },
        )
        print("PASS", out, flush=True)
    print("COMPLETE", shard, "seconds", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("shard", type=int, choices=range(rep.RULES["shards"]))
    a = p.parse_args()
    run(a.root, a.packed, a.source, a.shard)
