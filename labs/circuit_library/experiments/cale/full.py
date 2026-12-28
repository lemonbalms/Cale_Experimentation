"""Restartable offline Qwen4 evaluation on a local model."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.cale import pilot, protocol, report
from experiments.cale.preflight import REVISION, check_tokenizer, encode
from experiments.cale.routed import native

SEEDS = (101, 202, 303)
MAIN_CUT = 87.5


def device_map():
    root = "model.language_model."
    devices = {
        root + key: 0
        for key in ("embed_tokens", "rotary_emb", "hyper_connection_mixer")
    }
    devices.update({"model.visual": 0, "lm_head": 0})
    for layer in range(40):
        devices[root + f"layers.{layer}"] = 0 if layer < 12 else 2 if layer < 26 else 3
    # Accelerate's parent hook recursively moves all descendants. Keep the
    # entire layer with its 38.15 GiB embedding to avoid a transient copy.
    devices[root + "layers.1"] = 1
    return devices


def prepare_batches(tokenizer, rows):
    groups = defaultdict(list)
    for row in rows:
        tokens = encode(tokenizer, row["prompt"])
        groups[len(tokens)].append((row["id"], tokens))
    return list(groups.values())


def split_answer(tokens, stops, tokenizer):
    end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
    text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
    answer, status = pilot.final_answer(text, end < len(tokens))
    return {"answer": answer, "status": status, "tokens": end}


def jobs():
    names = ["t5", *(f"random-{seed}" for seed in SEEDS), "t1", "t3"]
    main = [(n, MAIN_CUT) for n in names[:4]]
    return main + [(n, c) for c in protocol.CUTS for n in names if (n, c) not in main]


def atomic(path, body):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def dump(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def fingerprint():
    digest = hashlib.sha256()
    for name in (
        "full.py",
        "routed.py",
        "pilot.py",
        "protocol.py",
        "preflight.py",
        "tasks.jsonl",
    ):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def generate_batch(model, tokenizer, batch):
    import torch

    x = torch.tensor(
        [tokens for _, tokens in batch],
        device=model.get_input_embeddings().weight.device,
    )
    before = time.monotonic()
    out = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=512,
        num_beams=1,
        use_cache=True,
        return_dict_in_generate=False,
    )
    tokens = out[:, x.shape[1] :].tolist()
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops)
    rows = [
        {"id": rid, **split_answer(ids, stops, tokenizer)}
        for (rid, _), ids in zip(batch, tokens, strict=True)
    ]
    print(
        "batch",
        rows[0]["id"],
        len(rows),
        "answers",
        round(time.monotonic() - before, 2),
        "s",
        "longest",
        max(r["tokens"] for r in rows),
        "completed",
        sum(r["status"] == "ok" for r in rows),
        flush=True,
    )
    return rows


def evaluate(model, tokenizer, batches, path):
    expected = {i for batch in batches for i, _ in batch}
    seen = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in seen or row["id"] not in expected:
                raise ValueError("duplicate or unknown row")
            seen[row["id"]] = row
    for batch in batches:
        pending = {i for i, _ in batch} - seen.keys()
        if not pending:
            continue
        if len(pending) != len(batch):
            raise ValueError("partial batch on disk")
        for row in generate_batch(model, tokenizer, batch):
            seen[row["id"]] = row
        atomic(
            path,
            "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in seen.values()),
        )
    hits, fail = report.grade(path)
    print(
        path.name,
        "math",
        len(hits["math"]),
        "capital",
        len(hits["capital"]),
        "failed",
        fail,
        flush=True,
    )
    return hits, fail


def build_masks(out):
    for name in dict.fromkeys(n for n, _ in jobs()):
        folder = out / name
        folder.mkdir(exist_ok=True)
        atomic(folder / "baseline.jsonl", (out / "baseline.jsonl").read_text())
        sources = (
            protocol.masks(
                np.ones(protocol.SHAPE, dtype=np.float32), int(name.split("-")[1])
            )
            if name.startswith("random-")
            else protocol.masks(np.load(out / (name + ".npy"), allow_pickle=False))
        )
        for cut, keep in sources:
            path = folder / f"prune-{cut}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as file:
                    if not np.array_equal(keep, file["keep"]):
                        raise ValueError("mask changed on resume")
                continue
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, keep=keep, counts=keep.sum(axis=2))
            tmp.replace(path)


def run(model, tokenizer, out):
    import torch

    layers = model.model.language_model.layers
    experts = [layer.mlp.experts for layer in layers]
    if model.training or len(experts) != protocol.SHAPE[0]:
        raise ValueError("expected complete private Qwen4 in eval mode")
    rows = list(protocol.items())
    batches = prepare_batches(tokenizer, [r for r in rows if r["split"] != "trace"])
    calibration = [r for r in rows if r["split"] == "trace"]
    print("batches", [(len(b), len(b[0][1])) for b in batches], flush=True)
    with torch.inference_mode():
        probe = "Return the word ready."
        with native(experts):
            before = pilot.generate(model, tokenizer, probe)
        with native(experts, keep=np.ones(protocol.SHAPE, dtype=bool)):
            after = pilot.generate(model, tokenizer, probe)
        if before[2] != after[2] or not torch.equal(before[1], after[1]):
            raise ValueError("all-keep token mismatch")
        print("PASS unmasked vs all-keep", before[1].numel(), flush=True)
        with native(experts):
            _, fail = evaluate(model, tokenizer, batches, out / "baseline.jsonl")
        if fail == 40:
            raise ValueError("no completed baseline responses; inspect chat template")
        if not (out / "traces.ok").exists():
            with native(experts):
                pilot.collect(
                    model, tokenizer, experts, calibration, out, instrumentation=native
                )
            atomic(out / "traces.ok", "ok\n")
        build_masks(out)
        for number, (name, cut) in enumerate(jobs(), 1):
            folder = out / name
            print(f"condition {number}/24: {name} prune {cut}%", flush=True)
            with np.load(folder / f"prune-{cut}.npz", allow_pickle=False) as f:
                keep = f["keep"]
            with native(experts, keep=keep):
                evaluate(model, tokenizer, batches, folder / f"prune-{cut}.jsonl")
            dump(
                out / "progress.json",
                {"completed": 40 * (number + 1), "last": [name, cut]},
            )
        for name in dict.fromkeys(n for n, _ in jobs()):
            atomic(out / name / "report.md", report.table(out / name) + "\n")


def main():
    import torch
    import transformers
    from transformers import Qwen4MoeForConditionalGeneration

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "logs/full.ok").exists():
        raise RuntimeError("complete checkpoint verification required")
    start = time.monotonic()
    out = root / "results" / "full-1000"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "revision": REVISION,
        "source": fingerprint(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "devices": device_map(),
    }
    if (out / "run.json").exists() and json.loads(
        (out / "run.json").read_text()
    ) != manifest:
        raise ValueError("incompatible previous run")
    dump(out / "run.json", manifest)
    if torch.cuda.device_count() != 4:
        raise RuntimeError("four visible GPUs required")
    free = [round(torch.cuda.mem_get_info(i)[0] / 2**30, 2) for i in range(4)]
    print("free GiB", free, flush=True)
    if any(
        remaining < need for remaining, need in zip(free, (29, 43, 29, 29), strict=True)
    ):
        raise RuntimeError("insufficient memory for device map")
    torch.manual_seed(protocol.SEED)
    path = root / "models" / "Qwen4-35B-A3B" / REVISION
    tokenizer = check_tokenizer(path)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_kernels=False,
        device_map=device_map(),
        experts_implementation="eager",
        output_loading_info=True,
    )
    model.eval()
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError((key, str(info[key])[:500]))
    unexpected = [
        key for key in info.get("unexpected_keys", []) if not key.startswith("mtp.")
    ]
    if unexpected:
        raise ValueError(("unexpected weights", unexpected[:5]))
    if any(not v.is_cuda for v in model.parameters()):
        raise ValueError("unexpected CPU or meta parameter")
    print("loaded seconds", round(time.monotonic() - start, 1), flush=True)
    run(model, tokenizer, out)
    dump(
        out / "complete.json",
        {
            "evaluations": 1000,
            "elapsed_this_attempt_s": time.monotonic() - start,
            "peak_reserved_gib": [
                torch.cuda.max_memory_reserved(i) / 2**30 for i in range(4)
            ],
        },
    )
    print("PASS 1000 responses", flush=True)


if __name__ == "__main__":
    main()
