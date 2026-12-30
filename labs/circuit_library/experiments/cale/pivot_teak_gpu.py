"""Measure the same final shared channels across natural AC and BD exchanges."""

import json
import time
from unittest.mock import patch

import torch

from experiments.cale import full
from experiments.cale import pivot_palm_gpu as palm
from experiments.cale import pivot_teak as p
from experiments.cale import pivot_teak_edges as edges
from experiments.cale.causal_stats import check

pine, g, w, peer, yew = palm.pine, palm.g, palm.w, palm.peer, palm.yew


def freeze(dest, job, totals, norms):
    paths = [dest / f"selection-{j}.json" for j in range(3)]
    check(not paths[job].exists(), "fresh screen")
    full.atomic(paths[job], json.dumps([job, p.spec(), totals, norms], allow_nan=False))
    ranks = []
    deadline = time.monotonic() + 300
    for j, path in enumerate(paths):
        while not path.exists():
            check(time.monotonic() < deadline, "missing screen worker")
            time.sleep(0.25)
        idx, spec, values, lengths = json.loads(path.read_bytes())
        check(
            j == idx and spec == p.spec() and norms == lengths and len(values) == 512,
            "screen identity",
        )
        ranks.append(values)
    return p.select([sum(v) for v in zip(*ranks, strict=True)], norms)


def rank(ref, reader, W, ids):
    gain = ref["gate"].sigmoid().double()
    diff = ref["mid"].double() - peer(ref["mid"]).double()
    direction = (33 - ids.double())[:, None]
    return (diff * direction * gain * (reader @ W.double())).cpu().sum(0).tolist()


class Experiment(palm.Experiment):
    def measure(self, i, host, other, expert, reader, ids, score, rec, moved):
        if i < 8:
            W = expert.down_proj.weight
            if i % 2:
                rec["rank"] = rank(host, reader, W, ids)
                self.screen.append(rec["rank"])
            if i == 7:
                check(len(self.screen) == 4, "screen only")
                rec["norms"] = W.double().norm(dim=0).tolist()
                self.selected = freeze(
                    self.dest,
                    self.job,
                    [sum(v) for v in zip(*self.screen, strict=True)],
                    rec["norms"],
                )
                print("selected", self.selected["eight"], flush=True)
            return
        if i == 8:
            self.probe = edges.Interventions(expert, reader, self.selected)
            rec["geometry"] = self.probe.stats
        rec["selected"] = self.selected
        self.probe.inputs(expert, host)
        rec["contexts"] = {}
        for ctx in p.contexts(i):
            end = moved if ctx == "axis" else host
            bg = host if ctx == "native" else other
            values = self.probe.evaluate(other, end, end["z"], bg, score)
            if ctx == "native":
                check(values["scores"]["end"] == rec["native"], "natural endpoint")
            rec["contexts"][ctx] = values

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
            first.equal(peer(first))
            and (ids + peer(ids) == (66 if i < 24 else 68)).all()
            and (abs(ids - peer(ids)) == 2).all(),
            "pair alignment",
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
                seen = []

                def grab(module, args):
                    seen.append(args[0].reshape(64, 64, 2048)[:, -1].contiguous())

                with layer.mlp.shared_expert.gate_proj.register_forward_pre_hook(grab):
                    out, b = pine.trial.capture(layer, t["b"][0], h, attn)
                check(len(seen) == 1, "shared input")
                return out, {**b, "feature": seen[0]}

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
            moved = None
            if "axis" in p.contexts(i):
                # First compute host toward peer, then reverse rows to score toward host.
                step = (other.double() - x.double()) @ u
                target, rounding = yew.moved(x, u, step)
                rec["step"] = rounding
                _, rec["gram"] = g.s.rotate(x, target)
                moved = {k: peer(v) for k, v in apply(target).items()}
            other_ref = {k: peer(v) for k, v in base.items()}
            self.measure(
                i,
                base,
                other_ref,
                layer.mlp.shared_expert,
                reader,
                ids,
                score,
                rec,
                moved,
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
                and (i != 39 or pine.fir.oak.fit.digest(saved.ex.down) == self.hashes),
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
        g.base.execute(
            p,
            dest,
            packed,
            source,
            job,
            "teak",
            489,
            "lattice",
            operate,
            groups=len(p.PANELS),
        )


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
