"""Batch-preserving 23/24 interventions between intact, naturally scored sentences."""

import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.cale import carry_gpu as transfer
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import lookup_native as n
from experiments.cale import match_plan as p
from experiments.cale import tandem_gpu as g
from experiments.cale.causal_stats import check

SPEC = SimpleNamespace(
    ARMS=tuple(bg + "." + name for bg in ("live", "lock") for name in p.ARMS)
)
KEYS = g.keys(SPEC)
check(KEYS == p.KEYS, "output ordering")


def exchanged(x, y, pos, record, name):
    out = {}
    for suffix, v in zip(
        ("", ".n0", ".n1"), transfer.variants(x, y, pos, record, name), strict=True
    ):
        z = x.clone()
        z[:, pos] = v
        out[name + suffix] = z
    return out


def edits(x, where, donor, record):
    check(x.shape[0] == 8, "wrong batch size")
    ix = torch.arange(len(x), device=x.device)
    y = x[ix ^ p.MASKS[donor]]
    tag = where["first_tag"]
    check(torch.equal(x[:, :-40], y[:, :-40]), "pre-option states")
    if donor == "number":
        check(torch.equal(x[:, tag], y[:, tag]), "read future digit")
    target = where["target"]
    result = exchanged(x, y, target, record, "edit")
    result["other"] = transfer.replace(x, where["other"], y)
    if donor == "outside" and not where["region"]:
        check(torch.equal(result["edit"], x), "future context")
    return result


def paths(a, b, where, record):
    pos = where["target"]
    result = exchanged(b, a, pos, record, "block") | exchanged(
        a, b, pos, record, "keep"
    )
    result["near"] = transfer.replace(b, where["other"], a)
    result["rescue"] = transfer.replace(result["block"], pos, b)
    result["revert"] = transfer.replace(result["keep"], pos, a)
    check(
        torch.equal(result["rescue"], b) and torch.equal(result["revert"], a),
        "inexact restoration",
    )
    record["outside"] = (result["block"] != a).flatten(2).any(-1).sum(-1).tolist()
    return result


def before(z, ref, key, where):
    start = where["other" if key == "other" else "target"][0]
    z[:, :start] = ref[:, :start]
    return z


def initial(layer, b, h, where, donor):
    log = {}
    orig = st.forward(layer, b, h)
    v = edits(h, where, donor, log)
    first = {k: st.forward(layer, b, z) for k, z in v.items()}
    del v
    states = {}
    for mode in ("live", "lock"):
        src = (
            first
            if mode == "live"
            else {k: before(z.clone(), orig, k, where) for k, z in first.items()}
        )
        obs = {}
        group = src | paths(orig, src["edit"], where, obs)
        log[mode] = obs
        for k, z in group.items():
            states[mode + "." + k] = z.cpu()
        del group
    check(set(states) == set(SPEC.ARMS), "missing controls")
    return orig.cpu(), states, log


def advance(layer, b, current, arms, where):
    ref = st.forward(layer, b, current)
    for k, v in arms.items():
        z = st.forward(layer, b, v)
        if k.startswith("lock."):
            before(z, ref, k.split(".", 1)[1], where)
        v.copy_(z)
    return ref.cpu()


def validate(dense, negative):
    x = dict(zip(KEYS, dense, strict=True))
    for mode in ("live", "lock"):
        for suffix in ("", ".fixed"):

            def get(name, mode=mode, suffix=suffix):
                return x[mode + "." + name + suffix]

            check(
                torch.equal(get("edit"), get("rescue"))
                and torch.equal(get("revert"), x["base"]),
                "score replay",
            )
            if negative:
                for name in p.ARMS:
                    if name != "other":
                        check(torch.equal(get(name), x["base"]), "negative control")


def positions(row, site):
    return p.positions(row, site) | {
        "region": row["region"],
        "first_tag": p.positions(row, "tag")["target"][0],
    }


def trial(folder, ref, blocks, h, rows, mode, job, lm, head, load, smoke):
    donor, site = mode.split("-")
    dst = folder / f"trial-{mode}-{job}.json"
    signature = lab_plan.digest(ref)
    ids = [i for b in blocks for i in b["ids"]]
    if dst.exists() and not smoke:
        saved = preflight.read(dst)
        check(
            saved["mode"] == mode
            and saved["job"] == job
            and saved["reference"] == signature
            and saved["keys"] == KEYS
            and saved["ids"] == ids,
            "conflict",
        )
        print("verified existing", ref["seed"], job, mode, flush=True)
        return
    t0 = time.monotonic()

    def elapsed():
        return round(time.monotonic() - t0, 2)

    where = [positions(rows[b["offset"]], site) for b in blocks]
    layer = load(24)
    current = []
    states = []
    logs = []
    for b, a, pos in zip(blocks, h, where, strict=True):
        raw, branches, record = initial(layer, b, a.cuda(), pos, donor)
        current.append(raw)
        states.append(branches)
        logs.append(record)
    del branches
    st.release(layer)
    checkpoints = [elapsed()]
    if mode == p.MODES[0]:
        print("started", ref["seed"], job, mode, elapsed(), flush=True)
    for i in range(25, 39):
        layer = load(i)
        for j, b in enumerate(blocks):
            current[j] = advance(layer, b, current[j], states[j], where[j])
        st.release(layer)
        if i in (29, 34, 38):
            checkpoints.append(elapsed())
    layer = load(39)
    scores = []
    for j, b in enumerate(blocks):
        raw = [ref["scores"][i] for i in b["ids"]]
        dense = g.finish(
            layer, b, current[j].cuda(), states[j], raw, lm, head, spec=SPEC
        )
        validate(dense, donor == "outside" and not where[j]["region"])
        scores.append(dense)
        states[j] = None
    st.release(layer)
    report = {
        "seed": ref["seed"],
        "job": job,
        "mode": mode,
        "reference": signature,
        "rules": ref["rules"],
        "ids": ids,
        "keys": KEYS,
        "scores": torch.cat(scores, 1).tolist(),
        "logs": logs,
        "layers": checkpoints,
        "seconds": elapsed(),
    }
    if not smoke:
        full.atomic(
            dst, json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        )
    print(
        "match",
        ref["seed"],
        job,
        mode,
        "smoke" if smoke else "verified",
        report["seconds"],
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
        flush=True,
    )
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
    for b in blocks:
        chunk = rows[b["offset"] : b["offset"] + 8]
        check(
            b["ids"] == [v["id"] for v in chunk]
            and all(
                v["mask"] % 8 == i
                and positions(chunk[0], "both") == positions(v, "both")
                for i, v in enumerate(chunk)
            ),
            "mixed chunk",
        )
    h = [b.pop("initial") for b in blocks]
    for i in range(24):
        layer = load(i)
        for j, b in enumerate(blocks):
            h[j] = st.forward(layer, b, h[j]).cpu()
        st.release(layer)
    print("source", seed, job, tuple(h[0].shape), flush=True)
    for mode in p.MODES:
        trial(folder, ref, blocks, h, rows, mode, job, lm, head, load, smoke)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(*map(Path, sys.argv[1:4]), int(sys.argv[4]), sys.argv[5:] == ["smoke"])
