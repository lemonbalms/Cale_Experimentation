"""Test the two-stream prediction and install the disjointly calibrated C row."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from experiments.cale import pivot_aspen_gpu as a
from experiments.cale import pivot_oak as p
from experiments.cale import pivot_oak_fit as fit
from experiments.cale.causal_stats import check

g, w, s = a.g, a.w, a.s


def pulse(x, d):
    return (x.double() + p.PULSE * d).to(x.dtype)


def prepare(layer, t, i, vectors):
    proj = layer.mlp.shared_expert.down_proj
    axes = {
        k: g.axis(
            torch.tensor(vectors[k], device=proj.weight.device, dtype=torch.float64)
        )
        for k in ("AC", "BD")
    }
    grams, steps = {}, {}

    def movement(x, _, ids, panel):
        peer = g.s.peer(x)
        out = {p.NATIVE: x, p.FULL: peer}
        core, steps["core"] = a.exchange(x, peer, axes["AC"])
        for k, y in (("core", core), ("pulse", pulse(x, axes["AC"]))):
            out[k] = y
            turns, grams[k] = g.s.rotate(x, y)
            out.update({k + "." + q: z for q, z in turns.items()})
            steps["applied." + k] = ((y.double() - x.double()) @ axes["AC"]).tolist()
        out["bd"], steps["bd"] = a.exchange(x, peer, axes["BD"])
        check(tuple(out) == p.ARMS, "all perturbations")
        return out, {}

    with (
        patch.object(s.prev.p, "ARMS", p.ARMS),
        patch.object(s.prev.p, "SOURCES", p.SOURCES),
        patch.object(s.prev, "movement", movement),
    ):
        states = s.capture(layer, t, i, vectors)
    c = states[p.NATIVE]["mid"][:, p.TARGET]
    t["drop"] = {}
    for k in p.SOURCES:
        b = states[k]
        h = b["mid"].clone()
        check(
            s.inject(b, s.project(proj, h)).cpu().equal(t["tails"][k]),
            "natural channel",
        )
        h[:, p.TARGET] = c
        t["drop"][k] = s.inject(b, s.project(proj, h)).cpu()
    t["record"].update(
        grams=grams,
        steps=steps,
        values={
            k: states[k]["mid"][:, p.TARGET].tolist() for k in (p.NATIVE, *p.SOURCES)
        },
    )
    t["column"] = proj.weight[:, p.TARGET].detach().cpu().clone()


@contextmanager
def component(head, idx, row, undo):
    # The normal restoration path must use the independently saved delta.
    with torch.no_grad():
        original = head.weight[idx].clone()
        try:
            head.weight[idx].copy_(row)
            check(head.weight[idx].equal(row), "installed row")
            yield
            head.weight[idx].copy_(head.weight[idx].float() + undo)
            check(head.weight[idx].equal(original), "component recovery")
        finally:
            if not head.weight[idx].equal(original):
                head.weight[idx].copy_(original)


def evaluate(head, z, first, bank, k, state):
    original = a.raw(head, z)
    scores = {"original": a.pack(original, first)}
    for key in p.variants(k, state)[1:-1]:
        with component(head, 34, *bank[key]):
            y = a.raw(head, z)
            scores[key] = a.pack(y, first)
            y[:, 34] = original[:, 34]
            check(y.equal(original), "only decoder C may change")
    restored = a.raw(head, z)
    check(original.equal(restored), "restored vocabulary")
    scores["restore"] = a.pack(restored, first)
    return scores


def late(layer, lm, head, t, artifacts):
    batch = t["b"][0]
    h = t["states"]["clean"].clone()
    first = batch["x"][:, 40].to(head.weight.device).long()
    check(
        first.min() >= 32 and first.max() < 58 and (batch["last"] == 63).all(),
        "list positions",
    )
    mixer = lm.hyper_connection_mixer
    weights, _, _ = a.m.parameters(mixer)
    direction = t.pop("column").to(first.device).double()
    direction *= 1 + weights[0].double().reshape(4, 2048).mean(0)
    rows, undo, info = artifacts
    check(
        head.bias is None
        and head.weight.dtype == torch.bfloat16
        and fit.digest(head.weight[34]) == info["row"]
        and fit.digest(direction) == info["direction"],
        "upstream and readout fingerprints",
    )
    bank = {
        k: (r, u)
        for k, r, u in zip(
            p.EDITS, rows.to(first.device), undo.to(first.device), strict=True
        )
    }
    saved = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(saved)

    def forward(tail):
        h[:, -1] = tail
        ref = {}
        with ExitStack() as stack:
            w.hooks(stack, layer, ref, 7, True)
            y = w.g.st.forward(layer, batch, h)
        att = w.product(ref["attn"], ref["attn_gain"])
        mlp = w.product(ref["mlp"], ref["mlp_gain"])
        check((h[:, -1].to(y.device) + att + mlp).equal(y[:, -1]), "residual endpoint")
        return y, att, mlp

    def read(y, k, state):
        return evaluate(head, mixer(y[:, None])[:, 0], first, bank, k, state)

    try:
        original, _, _ = forward(t["tails"][p.NATIVE])
        data = {p.NATIVE: {"native": read(original[:, -1], p.NATIVE, "native")}}
        for k, tail in t.pop("drop").items():
            start, att, mlp = forward(tail)
            live, _, _ = forward(t["tails"][k])
            check(
                start[:, :-1].equal(original[:, :-1])
                and live[:, :-1].equal(original[:, :-1]),
                "unchanged prefix",
            )
            z = start[:, -1]
            item = {"drop": read(z, k, "drop"), "live": read(live[:, -1], k, "live")}
            if len(p.states(k)) > 2:
                end = t["tails"][k].to(z.device) + att + mlp
                for q in p.states(k)[2:]:
                    item[q] = read(a.streams(z, end, p.MASKS[q]), k, q)
            data[k] = item
        check(forward(t["tails"][p.NATIVE])[0].equal(original), "layer undo")
    finally:
        layer.mlp.experts = saved
    w.late_native(layer, lm, head, t)
    for k, v in data.items():
        base = t["out"]["scores"][k]
        packed = v["native" if k == p.NATIVE else "live"]["original"]
        check(
            packed
            == [
                u[:4] + [u[i - 32]] + ids + raw
                for i, u, ids, raw in zip(
                    first.tolist(),
                    base["letters"],
                    base["top"],
                    base["values"],
                    strict=True,
                )
            ],
            "full execution replay",
        )
    t["out"].update(readout=data, calibration=info)
    if t["frame"] % 4 == 3:
        print("verified frames", t["frame"] + 1, flush=True)


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()
    hashes, _, _ = p.old.old.old.selection(p.ROOT)
    artifacts = fit.read(folder)

    def operate(layer, slots):
        check(s.verify(layer, source) == hashes, "original checkpoint")
        for i, t in enumerate(slots):
            prepare(layer, t, i, vectors)
            check(s.verify(layer, source) == hashes, "restored checkpoint")
            t["record"]["restored"] = hashes

    def finish(layer, lm, head, t):
        late(layer, lm, head, t, artifacts)

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", finish),
    ):
        g.base.execute(p, dest, packed, source, job, "oak", 453, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
