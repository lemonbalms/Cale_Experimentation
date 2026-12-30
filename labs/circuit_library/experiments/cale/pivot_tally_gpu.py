"""Replay 64-row peer loads in both directions without borrowing target values."""

import hashlib
import json
import time

import torch

from experiments.cale import bank_kernel, full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_tally as p
from experiments.cale.causal_stats import check

N = 64
K = 8
E = 256


def peer_counts(idx, sl):
    check(idx.shape == (N * N, K), "route shape")

    def hist(data):
        return torch.histc(
            data.int() if data.is_cuda else data.float(), bins=E, min=0, max=E - 1
        ).long()

    return hist(idx) - hist(idx[sl])


def synthetic(args, sl, counts):
    x, idx, w = args
    # The target keeps its real row. Peers have no inputs or weights.
    route = torch.empty_like(idx)
    labels = torch.repeat_interleave(
        torch.arange(E, device=idx.device, dtype=idx.dtype),
        counts,
        output_size=(N - 1) * N * K,
    ).reshape(-1, K)
    route[: sl.start] = labels[: sl.start]
    route[sl] = idx[sl]
    route[sl.stop :] = labels[sl.start :]
    z, v = torch.zeros_like(x), torch.zeros_like(w)
    z[sl], v[sl] = x[sl], w[sl]
    return z, route, v


def fixed(ex, x, idx, w):
    from transformers.integrations.moe import _weighted_sum

    check(len(x) == N and idx.shape == (N, K) and len(ex.gu) == E, "grid")
    return _weighted_sum(bank_kernel.grid(ex, x, idx), w).to(x.dtype)


def first_projection(ex, args, sl):
    from transformers.integrations.moe import _grouped_linear

    x, idx, _ = args
    labels, perm = idx.flatten().sort()
    ends = torch.histc(labels.int(), bins=E, min=0, max=E - 1).cumsum(
        0, dtype=torch.int32
    )
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm), device=x.device)
    keep = inv[sl.start * K : sl.stop * K]
    check(labels[keep].equal(idx[sl].flatten()), "route order")
    return _grouped_linear(x[perm // K], ex.gu, ends)[keep].chunk(2, -1)


def prepare(lm, seq, trial):
    meta, pair = trial
    batches = [base.batch(lm, [seq[w] for w in words]) for words in pair]
    h = [b.pop("initial").cpu() for b in batches]
    slot = meta["slot"]
    check(h[0][slot].equal(h[1][slot]), "different initial state")
    return {
        "meta": meta,
        "b": batches,
        "h": h,
        "live": {},
        "counts": [],
        "masks": {},
        "scores": {},
    }


def step(layer, i, item, lm, head):
    slot = item["meta"]["slot"]
    sl = slice(N * slot, N * (slot + 1))
    loads, diagnostic, targets = [], [], {}
    incoming = [x.cuda() for x in item["h"]]
    for side, b in enumerate(item["b"]):

        def record(ex, args, out):
            loads.append(peer_counts(args[1], sl))
            if i == 0:
                diagnostic.append(
                    [v[sl].clone() for v in args]
                    + [v.clone() for v in first_projection(ex, args, sl)]
                    + [out[sl].clone()]
                )

        with layer.mlp.experts.register_forward_hook(record):
            y = st.forward(layer, b, incoming[side])
        key = p.SIDES[side] + ".native"
        targets[key] = y[slot].clone()
        item["h"][side] = y.cpu()
        if i == 39:
            item["scores"][key] = {
                k: v[slot] for k, v in base.output(lm, head, y, b).items()
            }
        del y
    check(len(loads) == 2, "loads")
    item["counts"].append(torch.stack(loads))
    if i == 0:
        check(
            all(diagnostic[0][j].equal(diagnostic[1][j]) for j in range(3)),
            "initial operands",
        )
        item["probe"] = [
            int((a != b).sum())
            for a, b in zip(diagnostic[0][3:], diagnostic[1][3:], strict=True)
        ]
    for side, b in enumerate(item["b"]):
        for mode in p.MODES[1:]:
            key = p.SIDES[side] + "." + mode
            h = incoming[side]
            if i:
                h[slot] = item["live"][key]

            def hook(ex, args, out, side=side, mode=mode):
                if mode == "first" and i:
                    return None
                result = out.clone()
                if mode == "grid":
                    result[sl] = fixed(ex, *(x[sl] for x in args))
                else:
                    for donor in [1 - side, side] if mode == "restore" else [1 - side]:
                        artificial = synthetic(args, sl, loads[donor])
                        result[sl] = ex.forward(*artificial)[sl]
                        if i == 0 and mode == "restore":
                            values = [*first_projection(ex, artificial, sl), result[sl]]
                            check(
                                all(
                                    a.equal(b)
                                    for a, b in zip(
                                        values, diagnostic[donor][3:], strict=True
                                    )
                                ),
                                "first projection replay",
                            )
                return result

            with layer.mlp.experts.register_forward_hook(hook):
                y = st.forward(layer, b, h)
            targets[key] = y[slot].clone()
            if i == 39:
                item["scores"][key] = {
                    k: v[slot] for k, v in base.output(lm, head, y, b).items()
                }
            del y
    item["live"] = targets
    for side, label in enumerate(p.SIDES):
        for mode in p.MODES:
            key = label + "." + mode
            row = item["masks"].setdefault(key, [])
            ref = [targets[s + ".native"] for s in p.SIDES] + [
                targets[p.SIDES[1 - side] + "." + mode]
            ]
            row.append(torch.stack([(targets[key] != x).any() for x in ref]))


def finalize(item):
    masks = {}
    for key, diffs in item["masks"].items():
        flags = torch.stack(diffs)
        bits = 1 << torch.arange(40, device=flags.device)
        masks[key] = (flags.long() * bits[:, None]).sum(0).tolist()
    return {
        "meta": item["meta"],
        "probe": item["probe"],
        "counts": torch.stack(item["counts"]).tolist(),
        "different": masks,
        "scores": item["scores"],
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"tally-{job}.json"
    check(not path.exists() and dest.name == "pivot-374", "output")
    summary = p.prior.prior.references()
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(hashlib.sha256(idx.read_bytes()).hexdigest() == summary["index"], "model")
    index = preflight.check_index(preflight.read(idx))
    trials = p.trials(summary, job)
    seq = p.prior.prior.screen.encode(
        tok, sorted({w for _, sets in trials for words in sets for w in words})
    )
    work = [prepare(lm, seq, t) for t in trials]
    check(len(lm.layers) == 40, "depth")
    t = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for item in work:
            step(layer, i, item, lm, head)
        st.release(layer)
        st.progress(i, t)
    result = {
        "job": job,
        "plan": lab_plan.digest(p.PLAN),
        "summary": lab_plan.digest(summary),
        "items": [finalize(x) for x in work],
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
