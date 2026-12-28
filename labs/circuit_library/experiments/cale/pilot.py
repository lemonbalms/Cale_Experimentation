"""Run fixed examples on an already loaded, private HF Qwen4 model in eval mode."""

import json
from pathlib import Path

import numpy as np

from experiments.cale.preflight import encode
from experiments.cale.protocol import SHAPE, TraceMeter, items, masks
from experiments.cale.report import table


def final_answer(text, ended):
    """Never grade or store an unfinished reasoning span as a final answer."""
    if not ended:
        return "", "limit"
    _, closed, answer = text.rpartition("</think>")
    if not closed or not answer.strip():
        return "", "empty"
    return answer.strip(), "ok"


def generate(model, tokenizer, prompt):
    import torch

    device = model.get_input_embeddings().weight.device
    inputs = torch.tensor([encode(tokenizer, prompt)], device=device)
    output = model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=512,
        do_sample=False,
        num_beams=1,
        return_dict_in_generate=False,
    )
    stop_ids = model.generation_config.eos_token_id
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    generated = output[0, inputs.size(1) :]
    ended = bool(generated.numel()) and generated[-1].item() in stop_ids
    return inputs, generated[:-1] if ended else generated, ended


def evaluate(model, tokenizer, rows, output):
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            _, generated, ended = generate(model, tokenizer, row["prompt"])
            decoded = tokenizer.decode(generated.tolist(), skip_special_tokens=False)
            answer, status = final_answer(decoded, ended)
            record = {"id": row["id"], "answer": answer, "status": status}
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)


def collect(model, tokenizer, experts, rows, out, *, instrumentation=None):
    import torch

    from experiments.cale.eager import instrument

    if instrumentation is not None:
        instrument = instrumentation
    total = np.zeros(SHAPE, dtype=np.float32)
    (out / "traces.jsonl").write_text("", encoding="utf-8")
    for i, row in enumerate(rows, 1):
        inputs, generated, ended = generate(model, tokenizer, row["prompt"])
        length = generated.numel()
        if length == 0:
            raise ValueError(f"no generated tokens in {row['id']}")
        replay = torch.cat((inputs, generated[None].to(inputs.device)), dim=1)
        meter = TraceMeter()
        with instrument(experts, meter=meter, prefix=inputs.size(1)):
            model(
                input_ids=replay,
                attention_mask=torch.ones_like(replay),
                use_cache=False,
                logits_to_keep=1,
            )
        total += meter.finish(length)
        with (out / "traces.jsonl").open("a") as stream:
            print(
                json.dumps({"id": row["id"], "tokens": length, "eos": ended}),
                file=stream,
            )
        if i in (1, 3, 5):
            np.save(out / f"t{i}.npy", total / i)


def run(model, tokenizer, destination, *, random_seeds=(101, 202, 303)):
    """Caller allocates weights and controls the device map. Never use a serving model."""
    import torch

    from experiments.cale.eager import instrument

    if model.training:
        raise ValueError("model must be in eval mode")
    layers = model.model.language_model.layers
    experts = [layer.mlp.experts for layer in layers]
    if len(experts) != SHAPE[0]:
        raise ValueError("requires the complete Qwen4-35B text stack")
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    evaluation = [r for r in items() if r["split"] != "trace"]
    calibration = [r for r in items() if r["split"] == "trace"]
    with torch.inference_mode():
        probe = "Return the word ready."
        before = generate(model, tokenizer, probe)
        with instrument(experts, keep=np.ones(SHAPE, dtype=bool)):
            after = generate(model, tokenizer, probe)
        if before[2] != after[2] or not torch.equal(before[1], after[1]):
            raise ValueError("all-keep token mismatch")
        baseline = out / "baseline.jsonl"
        evaluate(model, tokenizer, evaluation, baseline)
        collect(model, tokenizer, experts, calibration, out)
        conditions = [(f"t{i}", None) for i in (1, 3, 5)]
        conditions += [(f"random-{seed}", seed) for seed in random_seeds]
        for name, seed in conditions:
            folder = out / name
            folder.mkdir()
            (folder / baseline.name).write_bytes(baseline.read_bytes())
            if seed is not None:
                ranked = masks(np.ones(SHAPE, dtype=np.float32), seed)
            else:
                ranked = masks(np.load(out / f"{name}.npy", allow_pickle=False))
            for cut, keep in ranked:
                np.savez_compressed(
                    folder / f"prune-{cut}.npz", keep=keep, counts=keep.sum(axis=2)
                )
                with instrument(experts, keep=keep):
                    evaluate(
                        model, tokenizer, evaluation, folder / f"prune-{cut}.jsonl"
                    )
            (folder / "report.md").write_text(table(folder) + "\n", encoding="utf-8")
