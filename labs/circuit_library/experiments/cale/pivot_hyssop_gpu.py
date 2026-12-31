"""Separate carry and attention, then cross all final stream products."""

import json
import time
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_clary_gpu as prev
from experiments.cale import pivot_hyssop as p
from experiments.cale import pivot_hyssop_mixer as mixer
from experiments.cale.causal_stats import check

port, pre, st, old = prev.port, prev.pre, prev.st, prev.old


def capture(layer, t):
    cache = {}

    def connection(_, args, out):
        check(out[1][:, -1].equal(args[0][:, -1]), "carry")
        cache["gain"] = out[2][:, -1].clone()

    def attention(_, args, out):
        y = out[0] if isinstance(out, tuple) else out
        cache["content"] = y[:, -1].clone()

    with (
        layer.attn_hyper_connection.register_forward_hook(connection),
        layer.linear_attn.register_forward_hook(attention),
    ):
        h, r = prev.early_run(layer, t)
    pieces = (t["source"][:, -1].to(r["A"].device), cache["content"], cache["gain"])
    check(mixer.reconstruct(pieces, pieces, 0).equal(r["A"]), "carry plus attention")
    t.update(native=h, A=r["A"], M=r["M"].cpu())
    prev.s.c.permute(layer, t, h, 38)
    return r, pieces


def early(layer, pair, v):
    old.g.base.verify(layer)
    check(
        pair[0]["b"][0]["x"][:, 40:56:3].equal(pair[1]["b"][0]["x"][:, 40:56:3]),
        "same list",
    )
    refs = [capture(layer, t) for t in pair]
    for i, t in enumerate(pair):
        r, here = refs[i]
        alt, there = refs[1 - i]
        direction = v.to(r["A"].device)
        t["up"], t["up_geo"], t["alpha"] = {}, {}, {}
        for mask in range(1, 8):
            changed = mixer.reconstruct(here, there, mask)
            edits, inverse, geo = old.prev.controls(r["A"], changed, direction)
            alpha = (changed.double() - r["A"].double()) @ direction[0]
            t["alpha"][str(mask)] = alpha.tolist()
            if mask == 7:
                check(changed.equal(alt["A"]), "whole donor")
                t["geo"] = geo
            else:
                t["up"][p.upstream(mask)] = edits.cpu()
                t["up_geo"][str(mask)] = geo
        t["data"] = []
        for edit in edits:
            y, b = prev.early_run(layer, t, edit)
            check(y[:, :-1].equal(t["native"][:, :-1]), "38 prefix")
            t["data"].append((edit.cpu(), b["M"].cpu()))
        y, b = prev.early_run(layer, t, inverse)
        check(y.equal(t["native"]) and all(r[k].equal(b[k]) for k in r), "38 undo")
        t["undo"] = y[:, -1].clone()
        t["A"] = r["A"].cpu()
        t.pop("source")
    old.g.base.verify(layer)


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
    frozen, ties = mixer.mix.freeze(baseline, target)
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
        "baseline": mixer.mix.pack(baseline, index),
        "second_count": ties,
        "arms": {},
        "up_geo": t.pop("up_geo"),
        "alpha": t.pop("alpha"),
        "match": {},
    }
    for num, (arm, (x, m)) in enumerate(zip(p.ARMS, t.pop("data"), strict=True)):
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

        for mode, left, right in (("p", "0000", "1000"), ("d", "0111", "1111")):
            a, b = [prev.join(host, changed, k) for k in (left, right)]
            d, refs = mixer.probe(lm, head, weights, a, b, index, mode, arm == "axis")
            scores.update(d)
            out["match"].update(refs)
        for key, values in t["up"].items():
            # Carry changes reach the vocabulary by A alone. Leave M,T,L at source.
            state = prev.join(host, (values[num].to(dev), *host[1:]), "1000")
            scores[key] = mixer.mix.pack(raw(state), index)
        check(
            scores.pop("p0") == out["baseline"] and set(scores) == set(p.SCORES), "grid"
        )
        out["arms"][arm] = {"scores": scores}
    t.pop("up")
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
        dest.name == "pivot-613"
        and not path.exists()
        and start["spec"]
        == p.spec()
        == preflight.read(p.ROOT / "pivot-hyssop-inputs.json")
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
    params = mixer.mix.m.parameters(lm.hyper_connection_mixer)[0]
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
                        early(layer, trials[i - 1 : i + 1], v)
                else:
                    terminal(layer, lm, head, t, job, params)
                print("verified", depth, i + 1, flush=True)
            st.release(layer)
            st.progress(depth, clock)
    check(
        all(
            w.equal(dict(lm.hyper_connection_mixer.named_parameters())[k])
            for k, w in zip(mixer.mix.m.p.WEIGHTS, params, strict=True)
        ),
        "unchanged weights",
    )
    out = {
        "spec": p.spec(),
        "job": job,
        "prefix": pre.sha(prefix),
        "rows": [t["out"] for t in trials],
        "weights": weights,
        "mixer": mixer.mix.m.p.WEIGHTS,
        "vocabulary": port.ferry.edit.digest(head.weight[33]),
        "undo_layers": 2,
        "permutation_layers": 2,
    }
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
