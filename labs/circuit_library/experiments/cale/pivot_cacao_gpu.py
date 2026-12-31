"""Test head 22 at native precision, then change only the final inner product."""

import json

import torch

from experiments.cale import full, pack_model, preflight
from experiments.cale import pivot_cacao as p
from experiments.cale import pivot_rooibos_producers as prod
from experiments.cale import pivot_senna_gpu as g
from experiments.cale.causal_stats import check

port, prev, pre = g.port, g.prev, g.pre


def selected(x, weight, ids):
    return (x.double()[:, None] * weight[ids].double()).sum(-1)


def score(lm, head, y, r, t, job, v):
    i = t["idx"]
    letters = t["b"][0]["x"][:, 40:56:3].long()
    check(
        letters.tolist()
        == [[ord(c) - 33 for c in w] for pair in p.words(i)[job::3] for w in pair],
        "letters",
    )
    ids = letters[:, [p.position(i), p.position(i ^ 1)]]
    weights = g.mixer.mix.m.parameters(lm.hyper_connection_mixer)[0]
    a, m = t.pop("native38")

    def state(z):
        return ((z + m) + r["attention"]) + r["mlp"]

    baseline = prev.f.raw(lm, head, y[:, -1])
    check(
        state(a).equal(y[:, -1])
        and prev.f.raw(lm, head, t["roll"][:, -1].cuda()).equal(baseline.roll(17, 0)),
        "native",
    )
    native, x = g.vectors(lm, weights, state(a))
    check(
        head(x[:, None]).squeeze(1).equal(baseline) and head.bias is None, "bias free"
    )
    alpha = (t.pop("edit").double() - a.double()) @ v[0]
    edits, geometry = g.controls(a, alpha, v)

    def read(z):
        logits = head(z[:, None]).squeeze(1)
        check(torch.isfinite(logits).all(), "finite")
        native = logits.gather(1, ids)
        exact = selected(z, head.weight, ids)
        return torch.cat([native.double(), exact], 1).tolist()

    out = {"geometry": geometry, "base": read(x), "arms": {}}
    frozen, _ = g.mixer.mix.freeze(baseline, ids[:, 0])
    out["baseline"] = g.mixer.mix.pack(
        baseline,
        torch.cat((ids, frozen[:, None], torch.full_like(frozen[:, None], 33)), 1),
    )
    for arm, z in zip(p.ARMS, edits, strict=True):
        terms, vec = g.vectors(lm, weights, state(z))
        cross = g.cross(native, terms)
        out["arms"][arm] = {
            "direct": read(vec),
            "only": read(cross["14"]),
            "restored": read(cross["23"]),
        }
    restored = (edits[0].double() - (edits[0].double() - a.double())).to(a.dtype)
    check(
        state(restored).equal(y[:, -1])
        and prev.f.raw(lm, head, state(restored)).equal(baseline),
        "whole vocabulary recovery",
    )
    return out


def capture(layer, i, t, counters):
    inp = {}

    def remember(_, args):
        if "attention" not in inp:
            inp["attention"] = prev.last(args[0]).clone()

    def gain(_, args, out):
        if "attn_gain" not in inp:
            inp["attn_gain"] = out[2][:, -1].clone()

    with (
        layer.linear_attn.out_proj.register_forward_pre_hook(remember),
        layer.attn_hyper_connection.register_forward_hook(gain),
    ):
        y, r = pre.forward(layer, t, i, counters)
    row = {"op_inputs": inp, "start": r["start"], "mlp": r["mlp"]}
    check(prod.head_write(layer, row, row, 22).equal(r["attention"]), "original head")
    t["operands"] = row
    check((r["before"] + r["mlp"]).equal(y[:, -1]), "native MLP")


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"precision-{job}.json"
    check(
        dest.name == "pivot-627"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-cacao-inputs.json"),
        "design",
    )
    prior = preflight.read(p.ROOT / f"pivot-625/prefix-{job}.json")
    v = prev.old.prev.direction(folder).cuda()
    counters = [[0, 0, 0] for _ in range(40)]
    pair = []
    ref = pack_model.tensor(
        source,
        preflight.check_index(preflight.read(source / "model.safetensors.index.json")),
        preflight.PREFIX + "36.linear_attn.out_proj.weight",
    )
    seals = []

    def step(layer, lm, head, i, t):
        if i == 36:
            if not pair:
                check(layer.linear_attn.out_proj.weight.cpu().equal(ref), "head weight")
            capture(layer, i, t, counters)
            pair.append(t)
            if len(pair) == 2:
                check(
                    pair[0]["b"][0]["x"][:, 40:56:3].equal(
                        pair[1]["b"][0]["x"][:, 40:56:3]
                    ),
                    "paired list",
                )
                for j, x in enumerate(pair):
                    a, b = x["operands"], pair[1 - j]["operands"]
                    x["edit"] = (a["start"] + prod.head_write(layer, a, b, 22)) + a[
                        "mlp"
                    ]
                for x in pair:
                    del x["operands"]
                pair.clear()
            return
        y, r = pre.forward(layer, t, i, counters)
        if i == 37:
            t["edit"] = (t["edit"] + r["attention"]) + r["mlp"]
        if i == 38:
            t["native38"] = (r["before"], r["mlp"])
            t["edit"] = t["edit"] + r["attention"]
        if i == 39:
            t["idx"] = len(seals)
            t["out"] = score(lm, head, y, r, t, job, v)
            seals.append(port.ferry.edit.digest(head.weight[33]))

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        len(seals) == 4
        and len(set(seals)) == 1
        and not pair
        and out["weights"] == prior["weights"],
        "coverage",
    )
    out.update(
        fold=counters,
        spec=p.spec(),
        axis=p.AXIS,
        undo_layers=1,
        vocabulary=seals[0],
        head=port.ferry.edit.digest(ref),
    )
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("precision complete", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
