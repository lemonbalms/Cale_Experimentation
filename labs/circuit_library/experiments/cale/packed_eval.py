"""Score an independent packed checkpoint on the same prompts as study four."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

from experiments.cale import (
    cross_domain,
    full,
    packed_runtime,
    paired,
    paired_audit,
    preflight,
)


def sync():
    for i in range(3):
        torch.cuda.synchronize(i)


def memory():
    return {
        field: [round(func(i) / 2**30, 4) for i in range(3)]
        for field, func in [
            ("live", torch.cuda.memory_allocated),
            ("peak_allocated", torch.cuda.max_memory_allocated),
            ("peak_reserved", torch.cuda.max_memory_reserved),
        ]
    }


def evaluate(folder, model, tokenizer, prepared, mode):
    free, fixed = prepared
    out = folder / mode
    out.mkdir(exist_ok=True)
    if (out / "complete.json").exists():
        raise ValueError("already evaluated")
    for layer in model.model.language_model.layers:
        layer.mlp.experts.fast = mode == "direct"
    model.eval()
    sync()
    start = time.monotonic()
    choice = [r for batch in fixed for r in paired.choice_batch(model, *batch)]
    if len(choice) != 80:
        raise ValueError("incomplete rotations")
    full.dump(out / "choice.json", choice)
    sync()
    print(mode, "choices", round(time.monotonic() - start, 2), memory(), flush=True)
    latency = []
    for i, batch in enumerate(free):
        sync()
        start = time.monotonic()
        answers = full.generate_batch(model, tokenizer, batch)
        sync()
        latency.append(time.monotonic() - start)
        full.dump(out / f"free-{i}.json", answers)
    tasks = [x for x in cross_domain.questions() if x["series"] == "test"]
    values = paired_audit.score(out, tasks, True)
    summaries = {}
    for g in ("math", "capital"):
        c = Counter()
        for q in tasks:
            if q["split"] == g:
                c.update(values[q["id"]])
        summaries[g] = dict(c)
    record = {
        "mode": mode,
        "batches_s": latency,
        "cases": summaries,
        "memory_gib": memory(),
    }
    full.dump(out / "complete.json", record)
    print("PASS", json.dumps(record), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--modes", nargs="+", choices=["exact", "direct"], default=["exact", "direct"]
    )
    args = parser.parse_args()
    os.umask(0o077)
    if torch.cuda.device_count() != 3:
        raise RuntimeError("need three dedicated device IDs")
    for i in range(3):
        free, total = torch.cuda.mem_get_info(i)
        print("device", i, "free", free / 2**30, flush=True)
        if free < 13.6 * 2**30:
            raise RuntimeError("insufficient headroom")
        torch.cuda.set_per_process_memory_fraction(12.65 * 2**30 / total, i)
    start = time.monotonic()
    tok = preflight.check_tokenizer(args.path)
    rows = [x for x in cross_domain.questions() if x["series"] == "test"]
    prepared = paired.prepare(tok, {"tasks": rows})
    model = packed_runtime.load(args.path)
    sync()
    print("cold load", round(time.monotonic() - start, 2), memory(), flush=True)
    for mode in args.modes:
        if (args.out / mode / "complete.json").is_file():
            continue
        evaluate(args.out, model, tok, prepared, mode)


if __name__ == "__main__":
    main()
