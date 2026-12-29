"""Within-batch, same-query layer 23 substitutions and conditional layer 24 paths."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.cale import carry_gpu as t
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import lookup_native as n
from experiments.cale import span_data as data
from experiments.cale import span_plan as p
from experiments.cale import tandem_gpu as final
from experiments.cale.causal_stats import check


def edits(x):
    check(x.shape[:2] == (8, 94), "wrong batch")
    y = x[torch.arange(8, device=x.device) ^ 1]
    check(torch.equal(x[:, :-40], y[:, :-40]), "changed prefix")
    out = {}
    for key in p.CUBE:
        pos = (
            list(range(-40, 0))
            if key == "full"
            else sorted(
                i for ch in key for i in p.SITES["other" if ch == "o" else ch.upper()]
            )
        )
        check(len(pos) == len(set(pos)), "duplicate location")
        out[key] = t.replace(x, pos, y)
        check(torch.equal(t.replace(out[key], pos, x), x), "input restoration")
    check(
        torch.equal(out["full"], y) and torch.equal(t.replace(out["ljr"], p.D, y), y),
        "partition",
    )
    check(
        torch.equal(t.replace(out["lb"], p.S, y), out["lj"])
        and torch.equal(t.replace(out["ls"], p.B, y), out["lj"]),
        "delimiter mismatch",
    )
    return out, y


def controls(x, y, pos, log, key):
    actual, v0, v1 = t.variants(x, y, pos, log, key)
    direct = t.replace(x, pos, y)
    check(torch.equal(actual, direct[:, pos]), "incorrect site")
    rotated = []
    for values in (v0, v1):
        state = x.clone()
        state[:, pos] = values
        rotated.append(state)
    return direct, *rotated


def paths(a, b, cut, pos, log):
    block, b0, b1 = controls(b, a, pos, log, cut + ".block")
    keep, k0, k1 = controls(a, b, pos, log, cut + ".keep")
    rescue = t.replace(block, pos, b)
    revert = t.replace(keep, pos, a)
    check(torch.equal(rescue, b) and torch.equal(revert, a), "path restoration")
    return {
        cut + "." + k: v
        for k, v in {
            "block": block,
            "keep": keep,
            "block0": b0,
            "block1": b1,
            "keep0": k0,
            "keep1": k1,
            "near": t.replace(b, p.L, a),
            "rescue": rescue,
            "revert": revert,
        }.items()
    }


def initial(layer, b, h):
    raw, y = edits(h)
    native = st.forward(layer, b, h)
    states = {k: st.forward(layer, b, z) for k, z in raw.items()}
    log = {}
    for cut, pos in (("j", p.J), ("r", p.R)):
        edit, v0, v1 = controls(raw["l"], y, pos, log, cut + ".edit")
        check(torch.equal(edit, raw["l" + cut]), "conditional transfer")
        for j, v in enumerate((v0, v1)):
            states[f"{cut}.n{j}"] = st.forward(layer, b, v)
        states.update(paths(states["l"], states["l" + cut], cut, pos, log))
    check(set(states) == set(p.ARMS), "missing control")
    return native.cpu(), {k: states[k].cpu() for k in p.ARMS}, log


def propagate(
    lm, head, load, blocks, ref, offset, *, spec=p, reader=data, splice=initial
):
    layer = load(24)
    current, states, logs = [], [], []
    for b in blocks:
        native, arms, log = splice(layer, b, b.pop("layer23").cuda())
        current.append(native)
        states.append(arms)
        logs.append(log)
    del native, arms
    st.release(layer)
    for i in range(25, 39):
        layer = load(i)
        for j, b in enumerate(blocks):
            current[j] = st.forward(layer, b, current[j]).cpu()
            for v in states[j].values():
                v.copy_(st.forward(layer, b, v))
        st.release(layer)
        if i in (29, 34, 38):
            print(
                "layer",
                offset,
                i,
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
    layer = load(39)
    scores = []
    for j, b in enumerate(blocks):
        raw = [ref["scores"][k] for k in b["ids"]]
        dense = final.finish(
            layer, b, current[j].cuda(), states[j], raw, lm, head, spec=spec
        )
        reader.verify_scores(dense.numpy(), torch.tensor(raw).numpy())
        scores.append(dense)
        states[j] = None
    st.release(layer)
    return torch.cat(scores, 1), logs


@torch.inference_mode()
def run_study(
    folder, packed, source, job, smoke, *, spec, reader, batches, splice, name
):
    seed = spec.verify(folder)
    gates = reader.gate(folder.parent)
    ref = preflight.read(folder / f"plain-{job}.json")
    cohort = next(k for k, seeds in spec.COHORTS.items() if seed in seeds)
    check(
        lab_plan.digest(ref)
        == gates[cohort]["references"][3 * spec.COHORTS[cohort].index(seed) + job],
        "reference drift",
    )
    dst = folder / f"{name}-{job}.json"
    check(not dst.exists() or smoke, "existing results")
    lm, head, tok = st.load_trunk(packed)
    rows, blocks, info = batches(seed, job, tok, lm, spec=spec)
    meta = reader.identity(rows, ref, job)
    check(
        ref["input"] == info
        and ref["rows"] == lab_plan.digest(rows)
        and final.keys(spec) == spec.KEYS,
        "input drift",
    )
    check(meta["ids"] == [i for b in blocks for i in b["ids"]], "batch order")
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))

    def load(i):
        layer = lm.layers[i]
        layer.mlp.experts = st.raw_experts(source, ix, i)
        return layer

    if smoke:
        blocks = blocks[:4]
    start = time.monotonic()
    for b in blocks:
        b["layer23"] = b.pop("initial")
    for i in range(24):
        layer = load(i)
        for b in blocks:
            b["layer23"] = st.forward(layer, b, b["layer23"]).cpu()
        st.release(layer)
    h = max((b["layer23"] for b in blocks), key=torch.Tensor.numel)
    print("source", seed, job, tuple(h.shape), flush=True)
    # Keep at most 12 GiB of CPU states per shard. Never change the batch of eight.
    width = min(
        32, int(12 * 2**30 // (h.numel() * h.element_size() * (len(spec.ARMS) + 1)))
    )
    check(width >= 1, "state size")
    del h
    result, logs = [], []
    for offset in range(0, len(blocks), width):
        scores, chunk = propagate(
            lm,
            head,
            load,
            blocks[offset : offset + width],
            ref,
            offset,
            spec=spec,
            reader=reader,
            splice=splice,
        )
        result.append(scores)
        logs.extend(chunk)
        gc.collect()
        print("through", len(logs), round(time.monotonic() - start, 2), flush=True)
    if not smoke:
        reader.audit(logs)
        report = meta | {
            "logs": logs,
            "scores": torch.cat(result, 1).tolist(),
            "seconds": round(time.monotonic() - start, 2),
        }
        full.atomic(
            dst, json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        )
    print(name, seed, job, "smoke" if smoke else "complete", flush=True)


def run(folder, packed, source, job, smoke):
    return run_study(
        folder,
        packed,
        source,
        job,
        smoke,
        spec=p,
        reader=data,
        batches=n.batches,
        splice=initial,
        name="span",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        parser.add_argument(key, type=Path)
    parser.add_argument("job", type=int, choices=(0, 1, 2))
    parser.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(parser.parse_args()))
