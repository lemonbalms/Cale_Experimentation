"""Transport layer 37 operand and weight differences through a fixed residual and final stream pair."""

import json
import time
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_clary_gpu as prev
from experiments.cale import pivot_hyssop_gpu as h
from experiments.cale import pivot_hyssop_mixer as mixer
from experiments.cale import pivot_tulsi as p
from experiments.cale import pivot_tulsi_producers as producers
from experiments.cale.causal_stats import check

port, pre, st, old = prev.port, prev.pre, prev.st, prev.old


def project(x, source, donor, v):
    delta = donor.double() - source.double()
    alpha = delta @ v
    return (x.double() + alpha[:, None] * v).to(x.dtype), alpha


def early(layer, pair, v):
    old.g.base.verify(layer)
    check(
        pair[0]["b"][0]["x"][:, 40:56:3].equal(pair[1]["b"][0]["x"][:, 40:56:3]),
        "same list",
    )
    refs = [h.capture(layer, t) for t in pair]
    for i, t in enumerate(pair):
        r, here = refs[i]
        donor = pair[1 - i]
        alt, there = refs[1 - i]
        a = r["A"]
        direction = v.to(a.device)
        att = prev.s.c.product(here[1], here[2])
        end = prev.s.c.product(there[1], there[2])
        check(
            producers.parts(t, donor, 0).equal(here[0])
            and producers.parts(t, donor, 31).equal(there[0]),
            "native carry",
        )
        check(
            (here[0] + att).equal(a) and (there[0] + end).equal(alt["A"]), "A endpoints"
        )
        targets = {"p7": there[0] + att, "d0": here[0] + end, "d7": alt["A"]}
        targets.update({f"u{k}": producers.parts(t, donor, k) + att for k in p.MASKS})
        t["vectors"], t["geo"], t["alpha"] = {}, {}, {}
        for label, change in targets.items():
            arms, undo, geo = old.prev.controls(a, change, direction)
            check(a.equal(undo), "undo")
            test, alpha = project(a, a, change, direction[0])
            check(arms[0].equal(test), "projected change")
            t["vectors"][label] = arms.cpu()
            t["geo"][label] = geo
            t["alpha"][label] = alpha.tolist()
        t["weights"], t["coeff"] = {}, {}
        for name in p.WEIGHTS:
            for solo in (True, False):
                key = ("solo" if solo else "cut") + name
                entries = []
                coeff = []
                for kind in p.CUTS:
                    x, y = producers.edited(t, donor, name, kind, solo)
                    new, amount = project(a, x + att, y + att, direction[0])
                    entries.append(new.cpu())
                    coeff.append(amount.tolist())
                t["weights"][key] = entries
                t["coeff"][key] = coeff
        y, restored = prev.early_run(layer, t, undo)
        check(
            y.equal(t["native"]) and all(r[k].equal(restored[k]) for k in r), "38 undo"
        )
        t["undo"] = y[:, -1].clone()
        t["A"] = a.cpu()
    for t in pair:
        for k in ("changed", "source", "operands"):
            del t[k]
    old.g.base.verify(layer)


def vectors(lm, weights, u):
    parts = mixer.mix.m.parts(u, weights)
    terms = mixer.mix.terms(parts, weights[0])
    z = terms.mean(2).squeeze(1)
    check(lm.hyper_connection_mixer(u[:, None]).squeeze(1).equal(z), "mixer")
    return terms, z


def cross(x, y):
    return {"14": mixer.subset(x, y, 9), "23": mixer.subset(x, y, 6)}


def controls(a, b, z, mode, score):
    out = {}
    for suffix, origin, put, control in (
        ("Only", a, "14", "23"),
        ("Need", b, "23", "14"),
    ):
        c, stats = mixer.matched(origin, z[put], z[control])
        out[mode + suffix] = {"norms": stats, "scores": [score(r) for r in c]}
    return out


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
        "coeff": t.pop("coeff"),
        "alpha": t.pop("alpha"),
        "match": {},
        "weighted": {},
    }

    def score(z):
        return mixer.mix.pack(head(z[:, None]).squeeze(1), index)

    def state(x):
        return prev.join(host, (x, *host[1:]), "1000")

    native_terms, native_vector = vectors(lm, weights, native[:, -1])
    check(score(native_vector) == out["baseline"], "vocabulary")
    for num, arm in enumerate(p.ARMS):
        terms = {"p0": native_terms}
        mixed = {"p0": native_vector}
        for key, values in t["vectors"].items():
            terms[key], mixed[key] = vectors(lm, weights, state(values[num].to(dev)))
        scores = {key: score(value) for key, value in mixed.items() if key != "p0"}
        for mode in "pd":
            a, b = mode + "0", mode + "7"
            z = cross(terms[a], terms[b])
            scores.update({mode + k: score(v) for k, v in z.items()})
            if arm == "axis":
                out["match"].update(controls(mixed[a], mixed[b], z, mode, score))
        for name in p.BITS:
            for op in ("put", "drop"):
                key = op + name
                b, a = p.PAIRS[key]
                z = cross(terms[a], terms[b])
                scores.update({key + k: score(v) for k, v in z.items()})
        check(set(scores) == set(p.SCORES), "complete design")
        out["arms"][arm] = {"scores": scores}
    for k, entries in t.pop("weights").items():
        out["weighted"][k] = [
            mixer.mix.pack(raw(state(x.to(dev))), index) for x in entries
        ]
    t.pop("vectors")
    undo = st.forward(
        layer, t["b"][0], old.replace_last(t.pop("native"), t.pop("undo"))
    )
    check(
        undo.equal(native)
        and raw(undo[:, -1]).equal(baseline)
        and len(t["calls"]) == 3,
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
        dest.name == "pivot-617"
        and not path.exists()
        and start["spec"]
        == p.spec()
        == preflight.read(p.ROOT / "pivot-tulsi-inputs.json")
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
        for depth in (37, 38, 39):
            layer = lm.layers[depth]
            layer.mlp.experts = port.grid.Grid(st.raw_experts(source, index, depth))
            for i, t in enumerate(trials):
                if depth == 37:
                    x = pre.restore(folder, job, i, start["rows"][i])
                    t.update(source=x, roll=x.roll(17, 0))
                elif depth == 38:
                    if i % 2:
                        early(layer, trials[i - 1 : i + 1], v)
                else:
                    terminal(layer, lm, head, t, job, params)
                print("verified", depth, i + 1, flush=True)
            if depth == 37:
                checks = producers.run(layer, trials, source, index, v)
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
        "undo_layers": 3,
        "edits": checks,
        "permutation_layers": 3,
    }
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
