"""255. Exercise physical packages and matched controls on intact Qwen4 weights."""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, packed_runtime, preflight, readmap_gpu
from experiments.cale import lab_stream as st
from experiments.cale import shelf_pack as kit
from experiments.cale import shelf_plan as p
from experiments.cale.causal_stats import check

TOKEN_SHA = "f3b626c5a8548c49adfd4f3403cc7c4fa6a2c9f8e7a9bc377a933586186a70a0"
WAVES = 3


def load(packed, job):
    check(
        torch.cuda.device_count() == 1
        and torch.cuda.mem_get_info()[0] >= 13.25 * 2**30,
        "GPU slot",
    )
    torch.cuda.set_per_process_memory_fraction(
        12.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    tok = preflight.check_tokenizer(packed)
    seq, groups, meta = p.tokens(tok, job)
    path = p.ROOT / "shelf-inputs.json"
    check(kit.digest(path) == TOKEN_SHA and meta == preflight.read(path)[job], "tokens")
    model, _ = packed_runtime.skeleton(packed)
    model.eval().requires_grad_(False)
    model.to("cuda")
    head = model.lm_head.weight[meta["answers"]].clone()
    return model.model.language_model, head, seq, groups, meta


def prepare(lm, seq, groups):
    for keys in groups:
        last = [len(seq[i]) - 1 for i in keys]
        x = torch.tensor(
            [
                seq[i] + [0] * (max(last) - length)
                for i, length in zip(keys, last, strict=True)
            ],
            device="cuda",
        )
        h, kw = st.prepare(lm, x)
        yield {
            "x": x,
            "ids": keys,
            "last": torch.tensor(last, device=x.device),
            "initial": h,
            "kw": kw,
        }


def active(name):
    if name in ("reload", "union.readout"):
        return [g + ".candidate" for g in p.MASKS]
    if name.startswith("union."):
        return [g + "." + name.split(".")[1] for g in p.MASKS]
    if name == "clean" or name.startswith("readout."):
        return []
    return [name]


def bits(name):
    if name in ("reload", "union.readout"):
        return "erase"
    return name.split(".")[1] if name.startswith("readout.") else None


@contextmanager
def variant(layer, parts, patches, name):
    ex = layer.mlp.experts
    selected = [parts[k] for k in active(name)]
    op = bits(name) if patches else None
    w = layer.self_attn.v_proj.weight if op else None

    def change(erase):
        for part in selected:
            kit.apply(ex.gu, ex.down, part, erase=erase)
        if op:
            w.copy_(kit.toggle(w, patches[op]))

    change(True)
    if name == "reload":
        change(False)
    try:
        yield
    finally:
        if name != "reload":
            change(False)
        check(all(kit.exact(ex.gu, ex.down, x) for x in selected), "expert restore")


def bundles(folder, manifest, i, ex):
    parts = {}
    for g in p.MASKS:
        for suffix in ("candidate", "control"):
            name = g + "." + suffix
            part = kit.get(folder, manifest, f"{name}.{i}")
            parts[name] = {k: v.cuda() for k, v in part.items()}
            check(kit.exact(ex.gu, ex.down, parts[name]), "wrong network")
    patches = {}
    if i in p.SITES:
        patches = {
            k: v.cuda() for k, v in kit.get(folder, manifest, f"readout.{i}").items()
        }
    return parts, patches


def evaluate(lm, head, batches, source, index, folder, manifest, t):
    state = st.batch_state(batches, p.STEMS)
    scores = {k: {} for k in p.STEMS + p.TAILS}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        parts, patches = bundles(folder, manifest, i, layer.mlp.experts)
        if patches:
            weight = layer.self_attn.v_proj.weight
            check(
                readmap_gpu.fingerprint(weight) == manifest["v"][str(i)],
                "readout identity",
            )
        if i == min(p.SITES):
            for tag in p.TAILS:
                state[tag] = list(
                    state["union.candidate" if tag == "union.readout" else "clean"]
                )
        for tag, branch in state.items():
            with variant(layer, parts, patches, tag):
                for j, b in enumerate(batches):
                    h = st.forward(layer, b, branch[j])
                    branch[j] = h.cpu()
                    if tag == "reload":
                        check(
                            torch.equal(branch[j], state["clean"][j]),
                            "reloaded trajectory",
                        )
                    if i == 39:
                        scores[tag].update(st.decode(lm, head, h, b))
                    del h
            if patches:
                check(
                    readmap_gpu.fingerprint(weight) == manifest["v"][str(i)],
                    "readout restore",
                )
        del parts, patches
        st.release(layer)
        st.progress(i, t)
    check(scores["clean"] == scores["reload"] and len(lm.layers) == 40, "reload")
    return scores


@torch.inference_mode()
def run(dest, packed, source, folder, job, wave):
    t = time.monotonic()
    out = dest / f"scores-{job}-{wave}.json"
    check(not out.exists(), "completed wave")
    manifest = p.kit(folder)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    lm, head, seq, groups, meta = load(packed, job)
    batches = list(prepare(lm, seq, groups[wave::WAVES]))
    size = sum(b["initial"].nbytes for b in batches)
    check(size * len(p.STEMS + p.TAILS) < 22 * 2**30, "host capacity")
    print("wave", wave, "batch count", len(batches), "initial bytes", size, flush=True)
    scores = evaluate(lm, head, batches, source, index, folder, manifest, t)
    check(
        set(scores["clean"]) == {i for group in groups[wave::WAVES] for i in group},
        "identities",
    )
    result = {
        "job": job,
        "wave": wave,
        "input": lab_plan.digest(meta),
        "kit": p.KIT,
        "layers_recovered": 40,
        "scores": scores,
    }
    full.atomic(out, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("complete", job, wave, "seconds", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("dest", "packed", "source", "folder"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("wave", type=int, choices=range(WAVES))
    torch.set_num_threads(2)
    run(**vars(cli.parse_args()))
