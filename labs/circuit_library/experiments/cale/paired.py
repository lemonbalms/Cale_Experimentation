"""Evaluate paired free answers and forced choices on the original BF16 model."""

import argparse
import time
from pathlib import Path

import numpy as np

from experiments.cale import full, geometry, heldout, pilot, preflight
from experiments.cale.routed import native


def plan(root):
    out = root / "results" / geometry.STUDY
    files = {
        s: geometry.digest(Path(__file__).with_name(s + ".py"))
        for s in ("geometry", "paired", "heldout", "report")
    }
    return {
        "source": full.fingerprint(),
        "files": files,
        "revision": preflight.REVISION,
        "masks": geometry.digest(out / "masks.json"),
        "jobs": list(map(list, heldout.jobs())),
        "tasks": list(heldout.tasks()),
        "labels": heldout.LABELS,
        "rotations": [0, 1],
    }


def check(root):
    out = root / "results" / geometry.STUDY
    manifest = preflight.read(out / "plan.json")
    if manifest != plan(root):
        raise ValueError("different protocol")
    frozen = preflight.read(out / "masks.json")
    if any(
        geometry.digest(out / "masks" / (k + ".npy")) != row["hash"]
        for k, row in frozen["masks"].items()
    ):
        raise ValueError("mask changed")
    return manifest


def choice_input(tokenizer, rows):
    labels = []
    for letter in heldout.LABELS:
        code = tokenizer.encode(letter, add_special_tokens=False)
        if len(code) != 1:
            raise ValueError("need one token per choice")
        labels.append(code[0])
    if len(set(labels)) != 4:
        raise ValueError("repeated label")
    for rotation in (0, 1):
        for start in range(0, len(rows), 10):
            batch = []
            for row in rows[start : start + 10]:
                prompt, _ = heldout.choice(row, rotation)
                ids = preflight.encode(tokenizer, prompt)
                if not tokenizer.decode(ids).endswith("<think>"):
                    raise ValueError("unexpected thinking template")
                suffix = "\n\n</think>\n\n"
                ids = ids + tokenizer.encode(suffix, add_special_tokens=False)
                if any(
                    tokenizer.encode(suffix + x, add_special_tokens=False)[-1] != k
                    for x, k in zip(heldout.LABELS, labels, strict=True)
                ):
                    raise ValueError("label boundary changed")
                batch.append((row["id"], ids))
            yield rotation, labels, batch


def prepare(tokenizer, manifest):
    rows = manifest["tasks"]
    free = full.prepare_batches(tokenizer, rows)
    if [len(b) for b in free] != [20, 20]:
        raise ValueError("unexpected free batches")
    fixed = list(choice_input(tokenizer, rows))
    print(
        "free batches",
        [(len(b), len(b[0][1])) for b in free],
        "choice lengths",
        [(min(len(i) for _, i in b), max(len(i) for _, i in b)) for _, _, b in fixed],
        flush=True,
    )
    return free, fixed


def choice_batch(model, rotation, labels, batch):
    import torch

    # Read the last real prefix logit for each row. Later right padding is
    # outside this token's causal receptive field. No left shifts in n-grams.
    n = max(len(seq) for _, seq in batch)
    first = min(len(seq) for _, seq in batch) - 1
    device = model.get_input_embeddings().weight.device
    x = torch.tensor([seq + [0] * (n - len(seq)) for _, seq in batch], device=device)
    output = model(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        use_cache=False,
        logits_to_keep=n - first,
        return_dict=True,
    )
    logits = output.logits
    if logits.shape[:2] != (len(batch), n - first):
        raise ValueError("unexpected logits")
    positions = [len(seq) - 1 - first for _, seq in batch]
    selected = logits[list(range(len(batch))), positions][:, labels].float()
    if not torch.isfinite(selected).all().item():
        raise ValueError("invalid logits")
    values = selected.cpu().tolist()
    return [
        {"id": key, "rotation": rotation, "logits": value}
        for (key, _), value in zip(batch, values, strict=True)
    ]


def load_model(root):
    import torch
    from transformers import Qwen4MoeForConditionalGeneration

    if torch.cuda.device_count() != 4:
        raise RuntimeError("need four GPUs")
    free = [round(torch.cuda.mem_get_info(i)[0] / 2**30, 2) for i in range(4)]
    print("free GiB", free, flush=True)
    if any(a < b for a, b in zip(free, (29, 43, 29, 29), strict=True)):
        raise RuntimeError("device headroom insufficient")
    torch.manual_seed(full.protocol.SEED)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        root / "models" / "Qwen4-35B-A3B" / preflight.REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_kernels=False,
        device_map=full.device_map(),
        experts_implementation="eager",
        output_loading_info=True,
    )
    model.eval()
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError((key, str(info[key])[:300]))
    if any(not k.startswith("mtp.") for k in info.get("unexpected_keys", [])):
        raise ValueError("unexpected weights")
    if any(not v.is_cuda for v in model.parameters()):
        raise ValueError("offloaded weights")
    return model


def evaluate(model, tokenizer, out, manifest, prepared):
    import torch

    free, fixed = prepared
    experts = [layer.mlp.experts for layer in model.model.language_model.layers]
    if len(experts) != 40 or model.training:
        raise RuntimeError("different model")
    with torch.inference_mode():
        probe = "Return the word ready."
        with native(experts):
            a = pilot.generate(model, tokenizer, probe)
            sample = choice_batch(model, *fixed[0])
        with native(experts, keep=np.ones(full.protocol.SHAPE, dtype=bool)):
            b = pilot.generate(model, tokenizer, probe)
            repeat = choice_batch(model, *fixed[0])
        if not torch.equal(a[1], b[1]) or a[2] != b[2] or sample != repeat:
            raise ValueError("all-keep parity failed")
        print("PASS all-keep", a[1].numel(), "tokens + 10x4 label logits", flush=True)
        totals = {"free": 0, "choice": 0, "finished": 0}
        for index, (method, cut, generate) in enumerate(manifest["jobs"], 1):
            name = f"{cut}-{method}"
            folder = out / name
            folder.mkdir(exist_ok=True)
            print("condition", index, "of", len(manifest["jobs"]), name, flush=True)
            keep = (
                None
                if not cut
                else np.load(geometry.mask_path(out, cut, method), allow_pickle=False)
            )
            start = time.monotonic()
            with native(experts, keep=keep):
                target = folder / "choice.json"
                if not target.exists():
                    scores = []
                    for group in fixed:
                        scores.extend(choice_batch(model, *group))
                    full.dump(target, scores)
                totals["choice"] += len(preflight.read(target))
                if generate:
                    for k, batch in enumerate(free):
                        target = folder / f"free-{k}.json"
                        if not target.exists():
                            full.dump(
                                target, full.generate_batch(model, tokenizer, batch)
                            )
                        answers = preflight.read(target)
                        if [r["id"] for r in answers] != [i for i, _ in batch]:
                            raise ValueError("incomplete free batch")
                        totals["free"] += len(answers)
                        if cut == 0 and all(r["status"] != "ok" for r in answers):
                            raise RuntimeError("baseline failed")
            totals["finished"] = index
            full.dump(out / "progress.json", totals)
            print(
                "done",
                name,
                totals,
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
    if totals != {"choice": 2480, "free": 840, "finished": 31}:
        raise ValueError("wrong result count")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "results" / geometry.STUDY
    start = time.monotonic()
    if not (root / "logs/full.ok").is_file() or (out / "complete.json").exists():
        raise RuntimeError("unverified checkpoint or run complete")
    manifest = plan(root) if args.freeze else check(root)
    path = root / "models" / "Qwen4-35B-A3B" / preflight.REVISION
    tokenizer = preflight.check_tokenizer(path)
    prepared = prepare(tokenizer, manifest)
    if args.freeze:
        if (out / "plan.json").exists() and manifest != preflight.read(
            out / "plan.json"
        ):
            raise RuntimeError("protocol already frozen")
        full.dump(out / "plan.json", manifest)
        check(root)
        print("PASS frozen plan", geometry.digest(out / "plan.json"))
        return
    import torch
    import transformers

    model = load_model(root)
    print("loaded", round(time.monotonic() - start, 1), "seconds", flush=True)
    totals = evaluate(model, tokenizer, out, manifest, prepared)
    full.dump(
        out / "complete.json",
        {
            **totals,
            "elapsed_s": time.monotonic() - start,
            "peak_reserved_gib": [
                torch.cuda.max_memory_reserved(i) / 2**30 for i in range(4)
            ],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "plan": geometry.digest(out / "plan.json"),
        },
    )
    print("PASS complete", totals, flush=True)


if __name__ == "__main__":
    main()
