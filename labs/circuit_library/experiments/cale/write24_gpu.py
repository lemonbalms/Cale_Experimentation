"""Disentangle the actual incoming state and the two writes at the output of layer 24."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import lookup_native as native
from experiments.cale import match_gpu as match
from experiments.cale import match_plan as parent
from experiments.cale import write24_plan as p
from experiments.cale.causal_stats import check


def capture(layer, b, h, sites):
    """Capture the realized increments with the model's own gate values and order."""
    check(
        layer.layer_type == "linear_attention" and layer.ple is None, "unexpected block"
    )
    saved = {}

    def save(key, tensor):
        check(key not in saved, "duplicate call")
        saved[key] = tensor

    def attention_in(_, args, out):
        check(torch.equal(out[1], h), "different incoming residual")
        save("ag", out[2][:, sites])

    def attention_out(_, args, out):
        save("a", write(out[:, sites], saved["ag"]))

    def expert_in(_, args, out):
        save("mid", out[1][:, sites])
        save("eg", out[2][:, sites])

    def expert_out(_, args, out):
        save("e", write(out[:, sites], saved["eg"]))

    handles = []
    try:
        for module, fn in (
            (layer.attn_hyper_connection, attention_in),
            (layer.linear_attn, attention_out),
            (layer.mlp_hyper_connection, expert_in),
            (layer.mlp, expert_out),
        ):
            handles.append(module.register_forward_hook(fn))
        z = st.forward(layer, b, h)
    finally:
        for handle in handles:
            handle.remove()
    r = h[:, sites]
    a, e = saved["a"], saved["e"]
    check(
        torch.equal(r + a, saved["mid"]) and torch.equal((r + a) + e, z[:, sites]),
        "operand mismatch",
    )
    return z, (r, a, e)


def write(value, weight):
    return (value.unsqueeze(-2) * weight.unsqueeze(-1)).flatten(-2)


def factorial(original, edited):
    check(
        len(original) == len(edited) == 3
        and all(
            x.shape == original[0].shape and x.dtype == original[0].dtype
            for x in (*original, *edited)
        ),
        "operand shape",
    )

    def state(parts):
        r, a, e = parts
        return (r + a) + e

    selections = [
        [edited[i] if mask & (1 << i) else original[i] for i in range(3)]
        for mask in range(8)
    ]
    values = {f"m{j}": state(parts) for j, parts in enumerate(selections)}
    selections[1][0] = original[0]
    selections[6][0] = edited[0]
    reset, rescue = state(selections[1]), state(selections[6])
    check(
        torch.equal(reset, values["m0"]) and torch.equal(rescue, values["m7"]),
        "restore operands",
    )
    values["m0"], values["m7"] = reset, rescue
    return values


def splice(raw, changed, original, edited, where):
    target = where["target"]
    other = where["other"]
    check(
        len(target) == len(other) == 2 and len(set(target + other)) == 4,
        "mixed positions",
    )
    x, y = (tuple(v[:, :2] for v in operands) for operands in (original, edited))
    values = factorial(x, y)
    check(
        torch.equal(values["m0"], raw[:, target])
        and torch.equal(values["m7"], changed[:, target]),
        "endpoints",
    )
    check(torch.equal(original[0][:, 2:], edited[0][:, 2:]), "unrelated input")
    return values


def assemble(raw, changed, original, edited, where, donor_other):
    target, other = where["target"], where["other"]
    values = splice(raw, changed, original, edited, where)
    record = {}
    for name, source, dest in (("pass", "m0", "m1"), ("cut", "m7", "m6")):
        a, b = values[source], values[dest]
        _, n0, n1 = match.transfer.variants(a, b, [0, 1], record, name)
        values[name + ".n0"] = n0
        values[name + ".n1"] = n1
    values["other"] = (donor_other + original[1][:, 2:]) + original[2][:, 2:]
    check(set(values) == set(p.BRANCHES), "missing arm")
    arms = {}
    for key, patch in values.items():
        z = raw.clone()
        z[:, other if key == "other" else target] = patch
        # Each branch is advanced and overwritten independently.
        arms["live." + key] = z.cpu()
        arms["lock." + key] = arms["live." + key].clone()
    return arms, record


def initial(layer, b, h, where):
    ix = torch.arange(8, device=h.device) ^ parent.MASKS["letter"]
    check(
        h.shape[:2] == (8, 94) and torch.equal(h[:, :-40], h[ix, :-40]),
        "bad label donor",
    )
    t, o = where["target"], where["other"]
    donor = h[ix]
    edit = match.transfer.replace(h, t, donor)
    raw, original = capture(layer, b, h, t + o)
    changed, edited = capture(layer, b, edit, t + o)
    arms, log = assemble(raw, changed, original, edited, where, donor[:, o])
    return raw.cpu(), arms, log


def check_scores(dense, source):
    check(
        dense.shape == (len(p.KEYS), 8, 4) and torch.isfinite(dense).all(),
        "score shape",
    )
    for bg in ("live", "lock"):
        for suffix in ("", ".fixed"):
            for arm, ref in (("m0", "base"), ("m7", f"{bg}.keep{suffix}")):
                z = dense[p.KEYS.index(f"{bg}.{arm}{suffix}")]
                check(torch.equal(z, source[parent.KEYS.index(ref)]), "24 replay")
    check(torch.equal(dense[0], source[0]), "original replay")


def load_parent(folder, out, job, seed, ref):
    plan = preflight.read(out / "write24-plan.json")
    check(plan == p.PLAN, "plan changed")
    audit = preflight.read(out / "match-audit.json")
    p.parent_gate(audit)
    g = next(g for g, seeds in parent.COHORTS.items() if seed in seeds)
    index = 3 * parent.COHORTS[g].index(seed) + job
    src = audit["groups"][g]["inputs"][p.MODE][index]
    trial = preflight.read(folder / f"trial-{p.MODE}-{job}.json")
    check(
        src["trial"] == lab_plan.digest(trial)
        and trial["reference"] == src["reference"] == lab_plan.digest(ref)
        and trial["keys"] == parent.KEYS
        and trial["seed"] == seed
        and trial["job"] == job
        and trial["mode"] == p.MODE,
        "parent identity",
    )
    return trial, {
        "parent": src["trial"],
        "audit": lab_plan.digest(audit),
        "plan": lab_plan.digest(plan),
    }


@torch.inference_mode()
def run(folder, out, packed, source, job, smoke):
    seed = parent.verify(folder)
    dst = out / f"write24-{seed}-{job}.json"
    check(not dst.exists() or smoke, "existing measurement")
    check(p.KEYS == match.g.keys(p), "arm order")
    ref = preflight.read(folder / f"plain-{job}.json")
    trial, identity = load_parent(folder, out, job, seed, ref)
    lm, head, tok = st.load_trunk(packed)
    rows, blocks, info = native.batches(seed, job, tok, lm, spec=parent)
    check(
        ref["input"] == info and ref["rows"] == lab_plan.digest(rows),
        "different tokens",
    )
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )

    def load(i):
        layer = lm.layers[i]
        layer.mlp.experts = st.raw_experts(source, index, i)
        return layer

    ids = [name for b in blocks for name in b["ids"]]
    check(len(ids) == 512 and ids == trial["ids"], "different batches")
    baseline = torch.tensor(trial["scores"], dtype=torch.float32)
    check(baseline.shape == (len(parent.KEYS), 512, 4), "parent shape")
    if smoke:
        blocks = blocks[:4]
    locations = []
    for b in blocks:
        batch = rows[b["offset"] : b["offset"] + 8]
        w = parent.positions(batch[0], "tag")
        check(
            [row["id"] for row in batch] == b["ids"]
            and all(
                row["mask"] % 8 == j and parent.positions(row, "tag") == w
                for j, row in enumerate(batch)
            ),
            "batch layout",
        )
        locations.append(w)
    start = time.monotonic()

    def elapsed():
        return round(time.monotonic() - start, 3)

    h = [b.pop("initial") for b in blocks]
    for i in range(24):
        layer = load(i)
        for j, b in enumerate(blocks):
            h[j] = st.forward(layer, b, h[j]).cpu()
        st.release(layer)
    checkpoints = [elapsed()]
    layer = load(24)
    arms, logs = [], []
    for j, b in enumerate(blocks):
        h[j], values, record = initial(layer, b, h[j].cuda(), locations[j])
        arms.append(values)
        logs.append(record)
    del values
    st.release(layer)
    checkpoints.append(elapsed())
    for i in range(25, 39):
        layer = load(i)
        for j, b in enumerate(blocks):
            h[j] = match.advance(layer, b, h[j], arms[j], locations[j])
        st.release(layer)
        if i in (29, 34, 38):
            checkpoints.append(elapsed())
    layer = load(39)
    results = []
    for j, b in enumerate(blocks):
        raw = [ref["scores"][name] for name in b["ids"]]
        z = match.g.finish(layer, b, h[j].cuda(), arms[j], raw, lm, head, spec=p)
        check_scores(z, baseline[:, 8 * j : 8 * j + 8])
        results.append(z)
        arms[j] = None
    st.release(layer)
    data = identity | {
        "job": job,
        "seed": seed,
        "ids": ids,
        "keys": p.KEYS,
        "logs": logs,
        "scores": torch.cat(results, dim=1).tolist(),
        "layers": checkpoints,
        "seconds": elapsed(),
    }
    if not smoke:
        full.atomic(
            dst, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        )
    print(seed, job, "smoke" if smoke else "verified", data["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out", "packed", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("job", type=int, choices=(0, 1, 2))
    parser.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(parser.parse_args()))
