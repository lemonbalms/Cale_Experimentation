"""Within-batch first/last crossover, with the same path controls as 206–207."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import lookup_native as n
from experiments.cale import match_gpu as m
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check


def gate(root):
    """Recompute qualification on both cohorts and bind it to all 12 input files."""
    import numpy as np

    from experiments.cale import recombine_data as d

    saved = preflight.read(root / "recombine-native.json")
    check(set(saved) == set(p.COHORTS), "missing cohort")
    for group, seeds in p.COHORTS.items():
        values = []
        gold = []
        hashes = []
        for seed in seeds:
            rows = p.generate(seed)
            scores, refs = d.reference.reference(root / p.SEEDS[seed], p, rows)
            hashes.extend(refs)
            values.append(scores)
            gold.extend(row["prompt_gold"] for row in rows)
        current = d.grade(
            np.concatenate(values).reshape(*d.SHAPE, 4),
            np.asarray(gold).reshape(d.SHAPE),
        )
        check(
            saved[group]["references"] == hashes
            and saved[group]["pass"]
            and current["pass"],
            "native gate",
        )
    return saved


def causal_prefix(x):
    check(x.shape[:2] == (8, 94), "wrong batch")
    ix = torch.arange(8, device=x.device)
    for bit, start in ((1, -40), (2, -26)):
        check(
            torch.equal(x[:, :start], x[ix ^ bit, :start]),
            "future label changed prefix",
        )


def edits(x, where, donor, record):
    ix = torch.arange(8, device=x.device)
    y = x[ix ^ p.DONORS[donor]]
    out = m.exchanged(x, y, where["target"], record, "edit")
    out["other"] = m.transfer.replace(x, where["other"], y)
    return out


def initial(layer, b, h, where, donor):
    log = {}
    native = st.forward(layer, b, h)
    first = {k: st.forward(layer, b, z) for k, z in edits(h, where, donor, log).items()}
    arms = {}
    for mode in ("live", "lock"):
        src = (
            first
            if mode == "live"
            else {k: m.before(z.clone(), native, k, where) for k, z in first.items()}
        )
        log[mode] = {}
        group = src | m.paths(native, src["edit"], where, log[mode])
        for k, z in group.items():
            arms[mode + "." + k] = z.cpu()
    check(set(arms) == set(m.SPEC.ARMS), "missing controls")
    return native.cpu(), arms, log


def trial(folder, ref, blocks, h, mode, job, lm, head, load, smoke):
    donor, site = mode.split("-")
    where = p.positions(site)
    dst = folder / f"trial-{mode}-{job}.json"
    identity = {
        "seed": ref["seed"],
        "job": job,
        "mode": mode,
        "reference": lab_plan.digest(ref),
        "rules": ref["rules"],
        "ids": [i for b in blocks for i in b["ids"]],
        "keys": p.KEYS,
    }
    if dst.exists() and not smoke:
        saved = preflight.read(dst)
        check(all(saved[k] == v for k, v in identity.items()), "conflicting output")
        print("verified existing", ref["seed"], job, mode, flush=True)
        return
    t0 = time.monotonic()

    def elapsed():
        return round(time.monotonic() - t0, 2)

    layer = load(24)
    current, states, logs = [], [], []
    for b, a in zip(blocks, h, strict=True):
        native, arms, record = initial(layer, b, a.cuda(), where, donor)
        current.append(native)
        states.append(arms)
        logs.append(record)
    del arms
    st.release(layer)
    checkpoints = [elapsed()]
    for i in range(25, 39):
        layer = load(i)
        for j, b in enumerate(blocks):
            current[j] = m.advance(layer, b, current[j], states[j], where)
        st.release(layer)
        if i in (29, 34, 38):
            checkpoints.append(elapsed())
    layer = load(39)
    scores = []
    for j, b in enumerate(blocks):
        raw = [ref["scores"][k] for k in b["ids"]]
        dense = m.g.finish(
            layer, b, current[j].cuda(), states[j], raw, lm, head, spec=m.SPEC
        )
        m.validate(dense, False)
        scores.append(dense)
        states[j] = None
    st.release(layer)
    report = identity | {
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
        "recombine",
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
def run(folder, packed, source, job, smoke):
    seed = p.verify(folder)
    check(p.KEYS == m.KEYS and job in range(3), "specification")
    baseline = gate(folder.parent)
    ref = preflight.read(folder / f"plain-{job}.json")
    group = next(g for g in p.COHORTS if seed in p.COHORTS[g])
    check(
        lab_plan.digest(ref)
        == baseline[group]["references"][3 * p.COHORTS[group].index(seed) + job],
        "reference",
    )
    lm, head, tok = st.load_trunk(packed)
    rows, blocks, info = n.batches(seed, job, tok, lm, spec=p)
    check(ref["input"] == info and ref["rows"] == lab_plan.digest(rows), "prompt drift")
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
            and [v["mask"] for v in chunk] == list(range(8)),
            "batch order",
        )
    h = [b.pop("initial") for b in blocks]
    for i in range(24):
        layer = load(i)
        for j, b in enumerate(blocks):
            h[j] = st.forward(layer, b, h[j]).cpu()
        st.release(layer)
    for a in h:
        causal_prefix(a)
    print("source", seed, job, tuple(h[0].shape), flush=True)
    for mode in p.MODES:
        trial(folder, ref, blocks, h, mode, job, lm, head, load, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        parser.add_argument(key, type=Path)
    parser.add_argument("job", type=int, choices=(0, 1, 2))
    parser.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(parser.parse_args()))
