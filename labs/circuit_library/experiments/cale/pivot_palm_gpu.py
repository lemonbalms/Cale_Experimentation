"""Factor the last MLP write and edit only the output projection at the last token."""

import json
import time
from unittest.mock import patch

import torch

from experiments.cale import full
from experiments.cale import pivot_palm as p
from experiments.cale import pivot_palm_weights as weights
from experiments.cale import pivot_yew_gpu as yew
from experiments.cale.causal_stats import check

pine, g, w, peer = yew.pine, yew.g, yew.w, yew.peer


def freeze(dest, job, totals):
    paths = [dest / f"selection-{j}.json" for j in range(3)]
    check(not paths[job].exists(), "fresh selection")
    full.atomic(paths[job], json.dumps([job, p.spec(), totals], allow_nan=False))
    limit = time.monotonic() + 300
    ranks = []
    for j, path in enumerate(paths):
        while not path.exists():
            check(time.monotonic() < limit, "missing screening worker")
            time.sleep(0.25)
        idx, manifest, values = json.loads(path.read_bytes())
        check(idx == j and manifest == p.spec() and len(values) == 256, "screen job")
        ranks.append(values)
    return p.select([sum(v) for v in zip(*ranks, strict=True)])


def write(routed, shared, gate, gain):
    return w.product(routed + shared * gate.sigmoid(), gain)


def grid(refs, routes):
    out = {}
    for mask in range(32):
        out[mask] = write(
            routes[mask & 3],
            refs[(mask >> 2) & 1]["shared"],
            refs[(mask >> 3) & 1]["gate"],
            refs[mask >> 4]["mlp_gain"],
        )
    check(
        all(out[31 * i].equal(ref["write"]) for i, ref in enumerate(refs)), "full write"
    )
    return out


def factor(refs, routes, score, screen):
    writes = grid(refs, routes)
    data = {}
    for direct, ref in zip(p.DIRECT, refs, strict=True):
        h = {m: ref["z"] + v for m, v in writes.items()}
        row = {"scores": {str(m): score(v) for m, v in h.items()}}
        if not screen:
            nulls = {}
            for key, (start, end) in p.PATHS.items():
                turns, gram = g.s.rotate(h[start], h[end])
                nulls[key] = {"gram": gram, **{s: score(v) for s, v in turns.items()}}
            row["controls"] = nulls
        data[direct] = row
    return data


class Experiment:
    def __init__(self, source, axis, dest, job):
        self.source, self.axis, self.dest, self.job = source, axis, dest, job
        self.next = 0
        self.screen = []

    def evaluate(self, i, refs, reader, ex, H, ids, score, rec):
        mid, chosen, routes = weights.features(ex, refs)
        rec["grid"] = factor(refs, routes, score, i < 8)
        check(rec["grid"]["held"]["scores"]["0"] == rec["native"], "clean endpoint")
        if i < 8:
            if i % 2:
                values = [
                    weights.score(v, r, reader, ids)
                    for v, r in zip(chosen, refs, strict=True)
                ]
                rec["rank"] = (values[1] - values[0]).tolist()
                self.screen.append(rec["rank"])
            if i == 7:
                check(len(self.screen) == 4, "screen only")
                self.selected = freeze(
                    self.dest,
                    self.job,
                    [sum(x) for x in zip(*self.screen, strict=True)],
                )
                print("selected", self.selected, flush=True)
            return
        rec["selected"] = self.selected
        if i == 8:
            self.banks = weights.Banks(ex, H, reader, self.selected)
            rec["geometry"] = self.banks.stats
        edits = {}
        for j, ref in enumerate(refs):
            for k, arm, r, a in self.banks.replay(
                ex, H, ref, mid[j], chosen[j], i == 8
            ):
                update = write(r, a, ref["gate"], ref["mlp_gain"])
                for direct, base in zip(p.DIRECT, refs, strict=True):
                    edits[f"{direct}.{j}.{k}.{arm}"] = score(base["z"] + update)
        rec["edits"] = edits

    def late(self, layer, lm, head, t):
        i = t["frame"]
        check(i == self.next, "frame order")
        self.next += 1
        mixer = lm.hyper_connection_mixer
        if not i:
            self.matrices = pine.trial.verify(layer, self.source)
            self.hashes = pine.fir.oak.fit.digest(layer.mlp.experts.ex.down)
        dev = head.weight.device
        u = g.axis(torch.tensor(self.axis, dtype=torch.float64, device=dev))
        first = t["b"][0]["x"][:, 40].long().to(dev)
        ids = t["b"][0]["x"][:, 55].long().to(dev)
        check(
            first.equal(peer(first)) and (ids + peer(ids) == 66).all(), "pair alignment"
        )
        rec = t["record"]
        rec.update(
            axis=pine.fir.oak.fit.digest(u), matrices=self.matrices, down=self.hashes
        )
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
            rec["native"] = yew.pack(initial, first)

            reader = head.weight[32].double() - head.weight[34].double()
            reader /= reader.norm()
            rec["reader"] = pine.fir.oak.fit.digest(reader)

            def score(h):
                return yew.pack(logits(h), first)

            def apply(tail, attn=base):
                out, b = capture(tail, attn)
                check(out[:, :-1].equal(clean[:, :-1]), "frozen prefix")
                return b

            before = {key: v.clone() for key, v in base.items()}

            other = peer(x)
            step = (other.double() - x.double()) @ u
            target, rec["step"] = yew.moved(x, u, step)
            _, rec["gram"] = g.s.rotate(x, target)
            changed = apply(target)
            self.evaluate(
                i,
                (base, changed),
                reader,
                saved.ex,
                layer.mlp.shared_expert.down_proj.weight,
                ids,
                score,
                rec,
            )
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
                and (i != 23 or pine.fir.oak.fit.digest(saved.ex.down) == self.hashes),
                "matrices",
            )
            print("verified frames", i + 1, flush=True)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    study = Experiment(source, g.iris.r.data()["AC"], dest, job)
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
        g.base.execute(p, dest, packed, source, job, "palm", 485, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
