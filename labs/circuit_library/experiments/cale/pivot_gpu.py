"""Run Qwen4's full text experts and vocabulary. No answer options or generation cache."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, packed_runtime, preflight, shelf_plan
from experiments.cale import lab_stream as st
from experiments.cale import pivot_plan as p
from experiments.cale import shelf_pack as kit
from experiments.cale.causal_stats import check

TOKENS = "59ef7c15a9766a35f89ff6355dc149d281d6c8755dd3cfd2603103c76fc5ce36"


def load(packed):
    check(
        torch.cuda.device_count() == 1
        and torch.cuda.mem_get_info()[0] >= 13.25 * 2**30,
        "GPU slot",
    )
    torch.cuda.set_per_process_memory_fraction(
        12.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    tok = preflight.check_tokenizer(packed)
    model, _ = packed_runtime.skeleton(packed)
    model.eval().requires_grad_(False)
    model.to("cuda")
    return model.model.language_model, model.lm_head, tok


def batch(lm, seq):
    length = max(map(len, seq))
    x = torch.tensor([s + [0] * (length - len(s)) for s in seq], device="cuda")
    h, kw = st.prepare(lm, x)
    return {
        "x": x,
        "initial": h,
        "kw": kw,
        "last": torch.tensor([len(s) - 1 for s in seq], device=x.device),
    }


def output(lm, head, h, b):
    x = h[torch.arange(len(h), device=h.device), b["last"]]
    y = head(lm.hyper_connection_mixer(x[:, None])).squeeze(1).float()
    check(y.ndim == 2 and y.shape[1] > 100000 and torch.isfinite(y).all(), "vocab")
    v, k = y.topk(2)
    return {
        "letters": y[:, 32:58].cpu().tolist(),
        "top": k.cpu().tolist(),
        "values": v.cpu().tolist(),
    }


def window(h, starts, size):
    rows = torch.arange(len(starts))[:, None]
    at = torch.tensor(starts)[:, None] + torch.arange(-size, 0)
    return rows, at, h[rows, at]


def modify(h, donor, starts, tag):
    sibling = torch.arange(len(h)) ^ 1
    if tag in ("prefix", "cue", "bridge", "seen", "rebuild"):
        pos = torch.arange(h.shape[1])[None, :] - torch.tensor(starts)[:, None]
        use = {
            "cue": pos == -8,
            "bridge": (pos >= -7) & (pos < 0),
            "prefix": (pos >= -8) & (pos < 0),
            "seen": pos >= 0,
            "rebuild": pos >= -8,
        }[tag]
        y = torch.where(use.reshape(*use.shape, *([1] * (h.ndim - 2))), h[sibling], h)
        if tag == "rebuild":
            check(torch.equal(y, h[sibling]), "pre-cue mismatch")
            return y[sibling]
        return y
    check(tag in p.EDITS, "tag")
    size = 7 if tag.startswith("span") or tag == "quiet" else 8
    _, _, z = window(donor, starts, size)
    rows, at, orig = window(h, starts, size)
    offsets = torch.arange(len(h))
    src = (
        torch.full_like(offsets, 3)
        if tag in ("decoy", "quiet")
        else (offsets // 2 + int(tag[-1])) % 3
    ) * 2 + offsets % 2
    shift = z[src ^ 1].float() - z[src].float()
    out = h.clone()
    out[rows, at] = (orig.float() + shift).to(h.dtype)
    return out


def parts(layer, folder, manifest, i):
    ex = layer.mlp.experts
    result = {}
    for t in ("code.candidate", "code.control"):
        bundle = kit.get(folder, manifest, f"{t}.{i}")
        result[t] = {k: v.cuda() for k, v in bundle.items()}
        check(kit.exact(ex.gu, ex.down, result[t]), "checkpoint identity")
    return result


def evaluate(lm, head, batches, donor, source, index, folder, manifest, starts, t):
    state = st.batch_state(batches, p.STEMS)
    scores = {}
    prefix_errors = {}
    h0 = donor["initial"]
    for i, layer in enumerate(lm.layers):
        ex = st.raw_experts(source, index, i)
        layer.mlp.experts = ex
        bundles = parts(layer, folder, manifest, i)
        h0 = st.forward(layer, donor, h0).cpu()
        for tag, branch in state.items():
            part = bundles.get(tag)
            if part:
                kit.apply(ex.gu, ex.down, part, erase=True)
            if tag == "reload":
                part = bundles["code.candidate"]
                kit.apply(ex.gu, ex.down, part, erase=True)
                kit.apply(ex.gu, ex.down, part, erase=False)
            for j, b in enumerate(batches):
                h = st.forward(layer, b, branch[j])
                branch[j] = h.cpu()
                if tag == "reload" or tag.endswith(".rebuild"):
                    check(torch.equal(branch[j], state["clean"][j]), "restoration")
                if i == 39:
                    scores.setdefault(tag, []).append(output(lm, head, h, b))
                del h
            if part:
                if tag != "reload":
                    kit.apply(ex.gu, ex.down, part, erase=False)
                check(kit.exact(ex.gu, ex.down, part), "weight restore")
        if i in p.LEVELS:
            prefix_errors[i] = max(
                (window(h, starts, 8)[2].float() - window(h0, starts, 8)[2].float())
                .abs()
                .max()
                .item()
                for h in state["clean"]
            )
            for tag in p.EDITS:
                state[f"{i}.{tag}"] = [
                    modify(h, h0, starts, tag) for h in state["clean"]
                ]
            size = sum(h.nbytes for branch in state.values() for h in branch)
            check(size < 20 * 2**30, "host budget")
        del ex, bundles
        st.release(layer)
        st.progress(i, t)
    check(scores["reload"] == scores["clean"] and len(lm.layers) == 40, "score replay")
    return scores, prefix_errors


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    t = time.monotonic()
    path = dest / f"pilot-{job}.json"
    check(not path.exists(), "exists")
    lm, head, tok = load(packed)
    items = p.sample()[:24]
    seqs, meta = p.tensors(tok, items)
    check(meta["tokens"] == TOKENS and meta["letters"] == list(range(32, 58)), "tokens")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = [batch(lm, seqs[w]) for w in items[job::3]]
    donor = batch(lm, seqs[p.DONOR])
    scores, errors = evaluate(
        lm,
        head,
        batches,
        donor,
        source,
        index,
        folder,
        shelf_plan.kit(folder),
        meta["start"],
        t,
    )
    result = {
        "job": job,
        "meta": meta,
        "items": items[job::3],
        "scores": scores,
        "prefix_error": errors,
        "kit": shelf_plan.KIT,
        "restored_layers": 40,
        "rules": lab_plan.digest(p.RULES),
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("dest", "packed", "source", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
