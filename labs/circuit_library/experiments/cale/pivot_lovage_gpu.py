"""Cross the direct residual input and the final vocabulary readout at two endpoints."""

import json
import time
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_clary_gpu as prev
from experiments.cale import pivot_lovage as p
from experiments.cale import pivot_lovage_mixer as mixer
from experiments.cale.causal_stats import check

port, pre, st, old = prev.port, prev.pre, prev.st, prev.old


def terminal(layer, lm, head, t, job, weights):
    i = t["n"]
    dev = head.weight.device
    tokens = t["b"][0]["x"][:, 40:56:3].long()
    check(
        tokens.tolist()
        == [[ord(c) - 33 for c in w] for pair in p.words(i)[job::3] for w in pair],
        "inputs",
    )
    target = tokens[:, p.position(i)]
    rival = torch.tensor(
        [ord(c) - 33 for pair in p.rival(i)[job::3] for c in pair], device=dev
    )

    def raw(x):
        return prev.f.raw(lm, head, x)

    rolled = st.forward(layer, t["b"][1], t.pop("roll"))
    native, ref = prev.terminal_run(layer, t, t["native"])
    baseline = raw(native[:, -1])
    check(
        rolled.equal(native.roll(17, 0))
        and raw(rolled[:, -1]).equal(baseline.roll(17, 0)),
        "permutation",
    )
    del rolled
    frozen, ties = mixer.freeze(baseline, target)
    index = torch.stack([target, rival, frozen, torch.full_like(target, 33)], 1)
    product = ref["mid"][:, 140]
    host = (
        t["A"].to(dev),
        t["M"].to(dev),
        ref["attention"],
        prev.held(layer, ref, product),
    )
    check(prev.join(host, host, "0000").equal(native[:, -1]), "host")
    out = {
        "geo": t.pop("geo"),
        "baseline": mixer.pack(baseline, index),
        "second_count": ties,
        "arms": {},
    }
    for arm, (x, m, _, _) in zip(p.ARMS, t.pop("data"), strict=True):
        x, m = x.to(dev), m.to(dev)
        state = old.replace_last(t["native"], (x + m).cpu())
        y, r = prev.terminal_run(layer, t, state)
        check(y[:, :-1].equal(native[:, :-1]), "39 prefix")
        write = prev.held(layer, r, product)
        changed = (x, m, r["attention"], write)
        total = prev.join(host, changed, "1111")
        check(total.equal(r["z"] + write), "D")
        if arm == "axis":
            old.clamp(layer, t, state, r, product, total, lm, head)
        scores = {}
        stats = {}
        for mode, left, right in (("p", "0000", "1000"), ("d", "0111", "1111")):
            a, b = [prev.join(host, changed, k) for k in (left, right)]
            d, stats[mode] = mixer.probe(lm, head, weights, a, b, index)
            scores.update({mode + k: v for k, v in d.items()})
        check(
            scores.pop("p0") == out["baseline"] and set(scores) == set(p.SCORES), "grid"
        )
        out["arms"][arm] = {"scores": scores, "stats": stats}
    undo = st.forward(
        layer, t["b"][0], old.replace_last(t.pop("native"), t.pop("undo"))
    )
    check(
        undo.equal(native)
        and raw(undo[:, -1]).equal(baseline)
        and len(t["calls"]) == 8,
        "full recovery",
    )
    out["calls"] = t["calls"]
    t["out"] = out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    prefix = dest / f"prefix-{job}.json"
    start = preflight.read(prefix)
    check(
        dest.name == "pivot-609"
        and not path.exists()
        and start["spec"]
        == p.spec()
        == preflight.read(p.ROOT / "pivot-lovage-inputs.json")
        and start["axis"] == p.AXIS == pre.sha(folder / "axes.safetensors")
        and start["job"] == job
        and len(start["rows"]) == 24,
        "inputs",
    )
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == p.spec()["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(start["weights"][k] == v for k, v in weights.items()), "decoder identity")
    saved = port.pack_model.tensor(
        source, index, f"{preflight.PREFIX}38.{start['source']}.weight"
    )
    check(
        lm.layers[38].linear_attn.out_proj.weight.cpu().equal(saved)
        and port.ferry.edit.digest(saved) == start["weights"]["source38"],
        "attention identity",
    )
    seq = p.encode(tok, job)
    check(lab_plan.digest(seq) == start["tokens"], "token alignment")
    v = old.prev.direction(folder)
    params = mixer.m.parameters(lm.hyper_connection_mixer)[0]
    check(head.bias is None, "row linearity")
    trials = []
    for i, batch in enumerate(seq):
        b, rb = [port.base.batch(lm, x) for x in (batch, batch[-17:] + batch[:-17])]
        b.pop("initial")
        rb.pop("initial")
        trials.append({"b": (b, rb), "n": i, "calls": []})
    clock = time.monotonic()
    with patch.object(old.g.base.fold, "Fold", old.PrefixFold):
        for depth in (38, 39):
            layer = lm.layers[depth]
            layer.mlp.experts = port.grid.Grid(st.raw_experts(source, index, depth))
            for i, t in enumerate(trials):
                if depth == 38:
                    x = pre.restore(folder, job, i, start["rows"][i])
                    t.update(source=x, roll=x.roll(17, 0))
                    if i % 2:
                        prev.early(layer, trials[i - 1 : i + 1], v)
                else:
                    terminal(layer, lm, head, t, job, params)
                print("verified", depth, i + 1, flush=True)
            st.release(layer)
            st.progress(depth, clock)
    check(
        all(
            w.equal(dict(lm.hyper_connection_mixer.named_parameters())[k])
            for k, w in zip(mixer.m.p.WEIGHTS, params, strict=True)
        ),
        "unchanged weights",
    )
    out = {
        "spec": p.spec(),
        "job": job,
        "prefix": pre.sha(prefix),
        "rows": [t["out"] for t in trials],
        "weights": weights,
        "mixer": mixer.m.p.WEIGHTS,
        "vocabulary": port.ferry.edit.digest(head.weight[33]),
        "undo_layers": 2,
        "permutation_layers": 2,
    }
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
