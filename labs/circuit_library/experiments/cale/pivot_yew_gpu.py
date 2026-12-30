"""Evaluate simultaneous versus additive readout on fresh reciprocal pairs."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_pine_gpu as pine
from experiments.cale import pivot_yew as p
from experiments.cale.causal_stats import check

g, w, peer = pine.g, pine.w, pine.peer
pack = pine.old.alder.a.pack


def additive(start, solo_a, solo_b):
    # Subtract the shared baseline once, across the entire vocabulary.
    return solo_a.float() + solo_b.float() - start.float()


def moved(start, u, step):
    change = step.double()[:, None] * u
    after = (start.double() + change).to(start.dtype)
    actual = after.double() - start.double()
    return after, torch.stack(
        (step, (actual - change).norm(dim=1), actual @ u), 1
    ).tolist()


def fixed(ids):
    check(((ids == 32) | (ids == 34)).all(), "AC endpoints")
    return (ids.double() - 33) * p.STEP


def readouts(h, params, anchor, mixer):
    state = mix.parts(h, params)
    cells = {
        k: mix.cross(anchor, state, params[0], mask)
        for k, mask in zip(p.MIXERS, (1, 3, 5, 7), strict=True)
    }
    check(cells["native"].equal(mixer(h[:, None])[:, 0]), "mixer replay")
    return cells


def evaluate(tail, step, u, base, apply, logits, raw, first, mixer, params, initial):
    start = base["z"] + base["write"]
    anchor = mix.parts(start, params)
    target, rounding = moved(tail, u, step)
    turns, gram = g.s.rotate(tail, target)
    branch = pine.splice(base, apply(target))
    rotated = {s: pine.splice(base, apply(v)) for s, v in turns.items()}
    rec = {"gram": gram, "step": rounding, "paths": {}, "mixers": {}}
    for k, h in branch.items():
        pair, stats = g.s.rotate(start, h)
        rec["paths"][k] = {
            "gram": stats,
            "input_null": {s: pack(logits(v[k]), first) for s, v in rotated.items()},
            "output_null": {s: pack(logits(v), first) for s, v in pair.items()},
        }
    cells = {k: readouts(v, params, anchor, mixer) for k, v in branch.items()}
    for label in p.MIXERS:
        y = {k: raw(cells[k][label]) for k in p.BRANCHES}
        y["add"] = additive(initial, y["sum"], y["mlp"])
        rec["mixers"][label] = {k: pack(v, first) for k, v in y.items()}
        if label == "native":
            check(
                all(logits(branch[k]).equal(y[k]) for k in p.BRANCHES),
                "native mixed scores",
            )
    return rec


class Experiment:
    def __init__(self, source, axis):
        self.source, self.axis, self.next = source, axis, 0

    def late(self, layer, lm, head, t):
        i = t["frame"]
        check(i == self.next, "frame order")
        self.next += 1
        mixer = lm.hyper_connection_mixer
        if not i:
            self.matrices = pine.trial.verify(layer, self.source)
            self.params = mix.parameters(mixer)[0]
        dev = head.weight.device
        u = g.axis(torch.tensor(self.axis, dtype=torch.float64, device=dev))
        first = t["b"][0]["x"][:, 40].long().to(dev)
        ids = t["b"][0]["x"][:, 55].long().to(dev)
        check(
            first.equal(peer(first)) and (ids + peer(ids) == 66).all(), "pair alignment"
        )
        rec = t["record"]
        rec.update(axis=pine.fir.oak.fit.digest(u), matrices=self.matrices, probes={})
        saved = layer.mlp.experts
        layer.mlp.experts = w.prior.ReusePrefix(saved)
        try:

            def capture(tail, attn=None):
                h = t["states"]["clean"].clone()
                h[:, -1] = tail
                return pine.trial.capture(layer, t["b"][0], h, attn)

            def raw(z):
                return pine.old.alder.a.raw(head, z)

            def logits(h):
                return raw(mixer(h[:, None])[:, 0])

            x = t["tails"][p.NATIVE].to(dev)
            clean, base = capture(x)
            initial = logits(clean[:, -1])
            rec["native"] = pack(initial, first)
            anchor = mix.parts(clean[:, -1], self.params)
            start = mixer(clean[:, -1:])[:, 0]
            check(
                all(
                    z.equal(start)
                    for z in readouts(clean[:, -1], self.params, anchor, mixer).values()
                ),
                "base mixer identity",
            )

            def apply(tail, attn=base):
                out, b = capture(tail, attn)
                check(out[:, :-1].equal(clean[:, :-1]), "frozen prefix")
                return b

            before = {key: v.clone() for key, v in base.items()}

            def run(step):
                return evaluate(
                    x,
                    step,
                    u,
                    base,
                    apply,
                    logits,
                    raw,
                    first,
                    mixer,
                    self.params,
                    initial,
                )

            # The constant branch uses just the current ending and frozen basis.
            const = run(fixed(ids))
            other = peer(x)
            coord = (other.double() - x.double()) @ u
            rec["probes"] = {"axis": run(coord), "fixed": const}
            donor = pine.interchange(base)
            borrowed = apply(other, donor)
            check(
                all(borrowed[k].equal(donor[k]) for k in ("z", "write", "attention")),
                "peer state",
            )
            ref = logits(borrowed["z"] + borrowed["write"])
            check(ref.equal(peer(initial)), "full peer logits")
            undone, after = capture(x)
            check(
                undone.equal(clean)
                and logits(undone[:, -1]).equal(initial)
                and all(
                    after[k].equal(v) and base[k].equal(v) for k, v in before.items()
                ),
                "39 undo",
            )
        finally:
            layer.mlp.experts = saved
        w.late_native(layer, lm, head, t)
        if i % 4 == 3:
            check(
                pine.trial.verify(layer, self.source) == self.matrices
                and all(
                    a.equal(b)
                    for a, b in zip(mix.parameters(mixer)[0], self.params, strict=True)
                ),
                "matrices",
            )
            print("verified frames", i + 1, flush=True)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    study = Experiment(source, g.iris.r.data()["AC"])
    hashes, _, _ = pine.fir.oak.p.old.old.old.selection(p.ROOT)

    def operate(layer, slots):
        check(pine.old.alder.s.verify(layer, source) == hashes, "original 38")

        def build(x, ids, index):
            return {p.NATIVE: x, p.FULL: peer(x)}, {"restored": hashes}

        for i, t in enumerate(slots):
            g.s.early(layer, t, i, p, build)
            t["frame"] = i
        check(pine.old.alder.s.verify(layer, source) == hashes, "38 undo")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", study.late),
    ):
        g.base.execute(p, dest, packed, source, job, "yew", 481, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
