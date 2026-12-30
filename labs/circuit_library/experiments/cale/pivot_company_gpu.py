"""Replay original and changed batches with an equality-gated expert-output control."""

import hashlib
import json
import time

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_company as p
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale.causal_stats import check


def capture(layer, b, h, slot, ref, first, i, patch):
    taps = {}

    def compare(key, x):
        if ref is None:
            taps[key] = x.clone()
            return True
        if key in first:
            return False
        orig = ref[key]
        if x.equal(orig):
            return True
        diff = (x.float() - orig.float()).abs()
        first[key] = [
            i,
            int(torch.count_nonzero(diff)),
            float(diff.max()),
            int(torch.nonzero(diff.any(-1))[0, 0]),
        ]
        return False

    def attention(_, args, out):
        compare("after_attention", args[0][slot])

    def expert(_, args, out):
        x, idx, weights = args
        sl = slice(64 * slot, 64 * (slot + 1))
        values = {"input": x[sl], "ids": idx[sl], "weights": weights[sl]}
        for k, v in values.items():
            compare(k, v)
        equal = compare("routed", out[sl])
        if (
            patch
            and (not equal)
            and all(v.equal(ref[k]) for k, v in values.items())
            and not out[sl].equal(ref["routed"])
        ):
            y = out.clone()
            y[sl] = ref["routed"]
            first.setdefault("patches", []).append(i)
            return y
        return None

    def mlp(_, args, out):
        compare("mlp", out[slot])

    compare("incoming", h[slot])
    with (
        layer.mlp_hyper_connection.register_forward_hook(attention),
        layer.mlp.experts.register_forward_hook(expert),
        layer.mlp.register_forward_hook(mlp),
    ):
        result = st.forward(layer, b, h)
    compare("outgoing", result[slot])
    return result, taps


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"company-{job}.json"
    check(not path.exists() and dest.name == "pivot-372", "output")
    summary = p.prior.references()
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(hashlib.sha256(idx.read_bytes()).hexdigest() == summary["index"], "source")
    index = preflight.check_index(preflight.read(idx))
    trials = p.trials(summary, job)
    seq = p.prior.screen.encode(
        tok, sorted({w for _, sets in trials for batch in sets for w in batch})
    )
    work = []
    for meta, sets in trials:
        b = [base.batch(lm, [seq[w] for w in s]) for s in sets]
        h = [x.pop("initial").cpu() for x in b]
        work.append((meta, b, h, [{} for _ in b], []))
    t = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for meta, b, h, first, scores in work:
            ref = None
            for a in range(4):
                slot = (meta["slot"] + (17 if a == 1 else 0)) % 64
                y, taps = capture(
                    layer, b[a], h[a].to("cuda"), slot, ref, first[a], i, a == 3
                )
                if a == 0:
                    ref = taps
                if i == 39:
                    result = base.output(lm, head, y, b[a])
                    scores.append(
                        result if a < 2 else {k: v[slot] for k, v in result.items()}
                    )
                h[a] = y.cpu()
                del y
        st.release(layer)
        st.progress(i, t)
    result = {
        "job": job,
        "plan": lab_plan.digest(p.PLAN),
        "summary": lab_plan.digest(summary),
        "items": [
            {"meta": meta, "first": first, "scores": scores}
            for meta, b, h, first, scores in work
        ],
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
