"""Matched 23-layer interventions with independent blocked, rescued and reverted runs."""

import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.cale import axis_runtime as axis
from experiments.cale import carry_plan as p
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import lookup_native as n
from experiments.cale import tandem_gpu as g
from experiments.cale.causal_stats import check


def replace(x, pos, source):
    result = x.clone()
    result[:, pos] = source[:, pos]
    return result


def variants(x, y, pos, record, name):
    """Match the change of context itself, holding the tag background fixed."""
    a, b = x[:, pos], y[:, pos]
    rotations = axis.rotations(a)
    variants = [axis.rotate(a, b, i) for i in rotations]
    d = b.double() - a.double()
    ref = d.norm(dim=-1)
    angles = []
    errors = []
    for v in variants:
        w = v.double() - a.double()
        errors.append(((w.norm(dim=-1) - ref).abs() / ref.clamp_min(1e-30)).amax())
        angles.append((w * d).sum(-1) / ref.square().clamp_min(1e-30))
    err = float(torch.stack(errors).amax())
    check(err <= 1e-9, "wrong rotation size")
    record[name] = {
        "error": err,
        "length": ref.tolist(),
        "cos": torch.stack(angles).tolist(),
    }
    return b, *variants


def context(h, pos, mode, region, record):
    idx = torch.arange(len(h), device=h.device)
    check(len(h) == 8 and torch.equal(h[:, :-40], h[idx ^ 7, :-40]), "prefix mismatch")
    tag = pos["tag"]
    bit = p.MODES[mode]
    a = replace(h, tag, h[idx ^ bit])
    b = replace(h, tag, h[idx ^ bit ^ 4])
    if not region:
        check(torch.equal(a, b), "future donor changed tag")
        return {"A": a, "both": b}
    out = {"A": a, "other": replace(a, pos["other"], h[idx ^ 4])}
    for end, part in zip(
        ("", ".n0", ".n1"), variants(a, b, tag, record, "context"), strict=True
    ):
        for key, ix in (("first", [0]), ("second", [1]), ("both", [0, 1])):
            x = a.clone()
            x[:, [tag[i] for i in ix]] = part[:, ix]
            out[key + end] = x
        check(
            torch.equal(
                replace(out["first" + end], tag[1:], out["second" + end]),
                out["both" + end],
            ),
            "site combination",
        )
    check(torch.equal(out["both"], b), "wrong donor")
    return out


def path(a, b, pos, record):
    tag = pos["tag"]
    out = {}
    for key, x, y in (("block", b, a), ("keep", a, b)):
        for end, part in zip(
            ("", ".n0", ".n1"), variants(x, y, tag, record, key), strict=True
        ):
            z = x.clone()
            z[:, tag] = part
            out[key + end] = z
    out["near"] = replace(b, pos["near"], a)
    out["rescue"] = replace(out["block"], tag, b)
    out["revert"] = replace(out["keep"], tag, a)
    check(
        torch.equal(out["rescue"], b) and torch.equal(out["revert"], a),
        "failed restoration",
    )
    record["outside"] = (out["block"] != a).flatten(2).any(-1).sum(-1).tolist()
    return out


def lock(z, ref, key, pos):
    first = pos["other"][0] if key == "other" else pos["tag"][0]
    z[:, :first] = ref[:, :first]
    return z


def specs(region):
    return SimpleNamespace(
        ARMS=tuple(
            bg + "." + name
            for bg in p.BACKGROUNDS
            for name in (p.ARMS if region else p.NEGATIVE)
        )
    )


def start(layer, b, z, pos, mode, region):
    record = {}
    orig = st.forward(layer, b, z)
    edits = context(z, pos, mode, region, record)
    # Branch only after the complete layer operation. Never share post-splice state.
    live = {k: st.forward(layer, b, h) for k, h in edits.items()}
    del edits
    if mode == "aligned":
        check(torch.equal(live["A"], orig), "self splice")
    branches = {}
    for bg in p.BACKGROUNDS:
        group = (
            live
            if bg == "live"
            else {k: lock(v.clone(), live["A"], k, pos) for k, v in live.items()}
        )
        if region:
            obs = {}
            group = group | path(group["A"], group["both"], pos, obs)
            record[bg] = obs
        else:
            check(torch.equal(group["A"], group["both"]), "negative after 24")
        branches.update({bg + "." + k: v.cpu() for k, v in group.items()})
    check(set(branches) == set(specs(region).ARMS), "coverage")
    return orig.cpu(), branches, record


def advance(layer, b, current, states, pos):
    orig = st.forward(layer, b, current)
    for bg in p.BACKGROUNDS:
        ref = None
        for k, v in states.items():
            if not k.startswith(bg + "."):
                continue
            name = k.split(".", 1)[1]
            result = st.forward(layer, b, v)
            if name == "A":
                ref = result
            elif bg == "lock":
                lock(result, ref, name, pos)
            v.copy_(result)
    return orig.cpu()


def validate(scores, region, mode):
    keys = g.keys(specs(region))
    check(len(scores) == len(keys), "scores")
    m = dict(zip(keys, scores, strict=True))
    for bg in p.BACKGROUNDS:
        for end in ("", ".fixed"):

            def get(k, bg=bg, end=end):
                return m[bg + "." + k + end]

            if mode == "aligned":
                check(torch.equal(get("A"), m["base"]), "aligned native")
            if not region:
                check(torch.equal(get("both"), get("A")), "negative logits")
            else:
                check(
                    torch.equal(get("rescue"), get("both"))
                    and torch.equal(get("revert"), get("A")),
                    "replay logits",
                )


def write(folder, ref, blocks, h, positions, regions, mode, job, lm, head, load, smoke):
    dst = folder / f"trial-{mode}-{job}.json"
    sig = lab_plan.digest(ref)
    if not smoke and dst.exists():
        trial = preflight.read(dst)
        check(
            trial["reference"] == sig
            and trial["job"] == job
            and trial["mode"] == mode
            and len(trial["records"]) == 64,
            "conflict",
        )
        return
    start_time = time.monotonic()

    def progress(i):
        print(
            "carry",
            ref["seed"],
            job,
            mode,
            i,
            round(time.monotonic() - start_time, 1),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )

    layer = load(24)
    states = []
    current = []
    logs = []
    for b, z, pos, region in zip(blocks, h, positions, regions, strict=True):
        orig, arms, log = start(layer, b, z.cuda(), pos, mode, region)
        current.append(orig)
        states.append(arms)
        logs.append(log)
    st.release(layer)
    progress(24)
    for i in range(25, 39):
        layer = load(i)
        for j, b in enumerate(blocks):
            current[j] = advance(layer, b, current[j], states[j], positions[j])
        st.release(layer)
        if i in (29, 34, 38):
            progress(i)
    layer = load(39)
    records = []
    for j, b in enumerate(blocks):
        region = regions[j]
        raw = [ref["scores"][k] for k in b["ids"]]
        values = g.finish(
            layer, b, current[j].cuda(), states[j], raw, lm, head, spec=specs(region)
        )
        validate(values, region, mode)
        records.append(
            {
                "ids": b["ids"],
                "region": region,
                "scores": values.tolist(),
                "trace": logs[j],
            }
        )
        states[j] = None
    st.release(layer)
    obj = {
        "mode": mode,
        "job": job,
        "reference": sig,
        "rules": ref["rules"],
        "seed": ref["seed"],
        "keys": [g.keys(specs(i)) for i in range(2)],
        "records": records,
        "elapsed": round(time.monotonic() - start_time, 2),
    }
    if not smoke:
        full.atomic(dst, json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    progress("smoke" if smoke else "verified")
    gc.collect()


@torch.inference_mode()
def run(folder, packed, source, job, smoke=False):
    seed = p.verify(folder)
    ref = preflight.read(folder / f"plain-{job}.json")
    check(ref["seed"] == seed and ref["rules"] == p.SIGNED[seed], "reference")
    lm, head, tok = st.load_trunk(packed)
    rows, blocks, info = n.batches(seed, job, tok, lm, spec=p)
    check(ref["input"] == info and ref["rows"] == lab_plan.digest(rows), "rows changed")
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))

    def load(i):
        layer = lm.layers[i]
        layer.mlp.experts = st.raw_experts(source, ix, i)
        return layer

    if smoke:
        blocks = blocks[:4]
    positions = []
    regions = []
    for b in blocks:
        chunk = rows[b["offset"] : b["offset"] + 8]
        pos = p.positions(chunk[0])
        check(
            b["ids"] == [r["id"] for r in chunk]
            and all(
                p.positions(r) == pos and r["mask"] % 8 == i
                for i, r in enumerate(chunk)
            ),
            "ordering",
        )
        positions.append(pos)
        regions.append(chunk[0]["region"])
    h = [b.pop("initial") for b in blocks]
    for i in range(24):
        layer = load(i)
        for j, b in enumerate(blocks):
            h[j] = st.forward(layer, b, h[j]).cpu()
        st.release(layer)
    print("source", seed, job, tuple(h[0].shape), flush=True)
    for mode in p.MODES:
        write(
            folder, ref, blocks, h, positions, regions, mode, job, lm, head, load, smoke
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(*map(Path, sys.argv[1:4]), int(sys.argv[4]), sys.argv[5:] == ["smoke"])
