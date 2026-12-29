"""Original BF16 Qwen4 IFEval, resumable by deterministic batches on one 4-GPU host."""

import argparse
import gc
import os
import time
from pathlib import Path

from experiments.cale import causal_ifeval as ci
from experiments.cale import full, lab_plan, preflight

NAME = "q4-original"
ROOT = Path("results/causal-discovery-1")
FOLDER = ROOT / "ifeval"
OUT = FOLDER / NAME
PLAN = OUT / "plan.json"


def partition(rows, lengths):
    if len(rows) != len(lengths) or not rows or len({r.key for r in rows}) != len(rows):
        raise ValueError("invalid IFEval batch")
    order = sorted(zip(lengths, rows, strict=True), key=lambda x: x[0])
    groups = []
    batch = []
    for n, row in order:
        if n <= 0 or n > 1024:
            raise ValueError("prompt length out of range")
        if batch and (len(batch) >= 128 or n * (len(batch) + 1) > 10752):
            groups.append(batch)
            batch = []
        batch.append(row)
    return groups + [batch]


def configure(freeze=False):
    import torch
    from transformers import __version__

    from experiments.cale.mini_runtime import prompt

    if not Path("logs/full.ok").is_file():
        raise RuntimeError("verified original model required")
    tok = preflight.check_tokenizer(Path("models/Qwen4-35B-A3B") / preflight.REVISION)
    tok.padding_side = "left"
    rows = ci.examples(FOLDER)
    texts = [prompt(tok, row.prompt) for row in rows]
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    groups = partition(rows, [len(seq) for seq in ids])
    if sum(len(r.instruction_id_list) for r in rows) != 834:
        raise ValueError("changed benchmark")
    config = {
        "name": NAME,
        "model": preflight.MODEL,
        "revision": preflight.REVISION,
        "dtype": "bfloat16",
        "reasoning_effort": "off",
        "do_sample": False,
        "max_new_tokens": ci.LIMIT,
        "source": ci.REV,
        "data": ci.DATA,
        "torch": str(torch.__version__),
        "transformers": __version__,
        "devices": full.device_map(),
        "token_ids": lab_plan.digest(ids),
        "batches": [[r.key for r in g] for g in groups],
    }
    if freeze and not PLAN.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        full.dump(PLAN, config)
    if preflight.read(PLAN) != config:
        raise ValueError("changed generation contract")
    print("PLAN", lab_plan.digest(config), [len(g) for g in groups], flush=True)
    return (
        tok,
        rows,
        groups,
        dict(zip([r.key for r in rows], texts, strict=True)),
        lab_plan.digest(config),
    )


def checked(path, group, identity):
    doc = preflight.read(path)
    answers = doc["answers"]
    ci.check_outputs(group, answers)
    keys = [r.key for r in group]
    if (
        doc["plan"] != identity
        or doc["signature"] != lab_plan.digest([ci.DATA, NAME, keys, ci.LIMIT])
        or doc["digest"] != lab_plan.digest(answers)
        or keys != [v["key"] for v in answers]
    ):
        raise ValueError("inconsistent checkpoint")
    for rec in answers:
        if not 0 <= rec["tokens"] <= ci.LIMIT or rec["capped"] != (
            rec["tokens"] == ci.LIMIT
        ):
            raise ValueError("invalid generation length")
    return answers


def decode(model, tok, group, texts):
    x = tok(
        [texts[r.key] for r in group],
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    ).to("cuda:0")
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    start = time.monotonic()

    def progress(ids, scores):
        n = ids.shape[1] - x.input_ids.shape[1]
        if n == 1 or n % 128 == 0:
            print(
                "GENERATING",
                len(group),
                "step",
                n,
                "s",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        return False

    result = model.generate(
        **x,
        use_cache=True,
        do_sample=False,
        num_beams=1,
        max_new_tokens=ci.LIMIT,
        pad_token_id=tok.pad_token_id,
        stopping_criteria=[progress],
    )
    values = result[:, x.input_ids.shape[1] :].tolist()
    answers = []
    for r, seq in zip(group, values, strict=True):
        end = next((i for i, k in enumerate(seq) if k in stops), len(seq))
        if end == len(seq) and end != ci.LIMIT:
            raise ValueError("generation stopped without EOS")
        answers.append(
            {
                "key": r.key,
                "prompt": r.prompt,
                "response": tok.decode(seq[:end], skip_special_tokens=True),
                "tokens": end,
                "capped": end == ci.LIMIT,
            }
        )
    return answers


def execute():
    import torch

    from experiments.cale import paired, routed

    started = time.monotonic()
    tok, rows, groups, texts, identity = configure()
    if (OUT / "generated.json").exists():
        raise ValueError("already generated")
    model = paired.load_model(Path.cwd())
    experts = [b.mlp.experts for b in model.model.language_model.layers]
    if len(experts) != 40 or model.training:
        raise ValueError("wrong model")
    print("LOADED", round(time.monotonic() - started, 2), flush=True)
    responses = []

    def run(group, tag):
        path = OUT / f"batch-{tag}.json"
        branch = OUT / f"split-{tag}.json"
        if path.exists() and branch.exists():
            raise ValueError("ambiguous resume")
        if not path.exists() and not branch.exists():
            try:
                answers = decode(model, tok, group, texts)
            except torch.cuda.OutOfMemoryError:
                if len(group) == 1:
                    raise
                full.dump(branch, {"plan": identity, "keys": [r.key for r in group]})
                print("SPLIT", tag, len(group), flush=True)
            else:
                full.dump(
                    path,
                    {
                        "plan": identity,
                        "signature": lab_plan.digest(
                            [ci.DATA, NAME, [r.key for r in group], ci.LIMIT]
                        ),
                        "digest": lab_plan.digest(answers),
                        "answers": answers,
                    },
                )
        if branch.exists():
            if len(group) < 2 or preflight.read(branch) != {
                "plan": identity,
                "keys": [r.key for r in group],
            }:
                raise ValueError("invalid split")
            gc.collect()
            torch.cuda.empty_cache()
            n = len(group) // 2
            run(group[:n], tag + "a")
            run(group[n:], tag + "b")
            return
        data = checked(path, group, identity)
        responses.extend(data)
        print(
            "SAVED",
            tag,
            len(responses),
            "/",
            len(rows),
            "capped",
            sum(r["capped"] for r in responses),
            "elapsed",
            round(time.monotonic() - started, 2),
            "peak GiB",
            [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(4)],
            flush=True,
        )

    with torch.inference_mode(), routed.native(experts):
        for i, g in enumerate(groups):
            run(g, f"{i:03}")
    ci.check_outputs(rows, responses)
    full.dump(
        OUT / "generated.json",
        {
            "plan": identity,
            "n": len(responses),
            "digest": lab_plan.digest(responses),
            "elapsed": time.monotonic() - started,
            "tokens": sum(r["tokens"] for r in responses),
            "peak_gib": [torch.cuda.max_memory_reserved(i) / 2**30 for i in range(4)],
        },
    )
    print("PASS generated", len(responses), flush=True)


def provenance(folder):
    doc = preflight.read(folder / "generated.json")
    config = preflight.read(folder / "plan.json")
    if doc["plan"] != lab_plan.digest(config) or doc["n"] != 541:
        raise ValueError("invalid manifest")
    rows = ci.examples(folder.parent)
    by_key = {r.key: r for r in rows}
    replies = []
    batches = []
    for file in sorted(folder.glob("batch-*.json")):
        group = [by_key[r["key"]] for r in preflight.read(file)["answers"]]
        batches.append([r.key for r in group])
        replies.extend(checked(file, group, doc["plan"]))
    if doc["digest"] != lab_plan.digest(replies):
        raise ValueError("responses changed")
    aligned = ci.check_outputs(rows, replies)
    metadata = {
        "config": config,
        "receipt": doc,
        "actual_batches": batches,
        "lengths": [v["tokens"] for v in replies],
        "answer_hash": lab_plan.digest([aligned[r.prompt] for r in rows]),
    }
    return metadata


def verify_provenance(meta, run):
    if not run or run["name"] != NAME or run["answer_hash"] != meta["answer_hash"]:
        raise ValueError("unpaired original model responses")
    config, doc = meta["config"], meta["receipt"]
    if doc["plan"] != lab_plan.digest(config) or doc["n"] != 541:
        raise ValueError("missing original benchmark")
    required = {
        "name": NAME,
        "model": preflight.MODEL,
        "revision": preflight.REVISION,
        "dtype": "bfloat16",
        "reasoning_effort": "off",
        "do_sample": False,
        "max_new_tokens": ci.LIMIT,
        "source": ci.REV,
        "data": ci.DATA,
        "devices": full.device_map(),
    }
    if any(config[k] != v for k, v in required.items()):
        raise ValueError("changed model or decoding conditions")
    flat = [k for batch in meta["actual_batches"] for k in batch]
    planned = [k for batch in config["batches"] for k in batch]
    lengths = meta["lengths"]
    if (
        flat != planned
        or len(flat) != 541
        or len(set(flat)) != 541
        or set(flat) != set(run["keys"])
        or len(lengths) != 541
        or any(not isinstance(n, int) or not 0 <= n <= ci.LIMIT for n in lengths)
        or sum(lengths) != doc["tokens"]
    ):
        raise ValueError("inconsistent original generation")
    if {k for k, v in zip(flat, lengths, strict=True) if v == ci.LIMIT} != set(
        run["capped"]
    ):
        raise ValueError("token limit mismatch")


def score():
    meta = provenance(OUT)
    rows = ci.examples(FOLDER)
    ci.finish(ROOT, NAME, rows)
    from experiments.cale.causal_report import rescore

    verify_provenance(meta, rescore(ROOT, NAME))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "generate", "score"])
    action = parser.parse_args().mode
    if action == "freeze":
        configure(True)
    elif action == "generate":
        execute()
    else:
        score()
