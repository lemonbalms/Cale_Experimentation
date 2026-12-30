"""Measure held-out exchanges from all subsets through late language-model readout."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_lattice_gpu as lattice
from experiments.cale import pivot_palm_gpu as palm
from experiments.cale import pivot_plum as p
from experiments.cale import pivot_plum_path as path
from experiments.cale.causal_stats import check

pine, g, w, peer, yew = palm.pine, palm.g, palm.w, palm.peer, palm.yew


def compare(route, refs, pack, logits, raw):
    rows, extra, cuts, geo = route.run(refs)
    native, target = rows[0], rows[-1]
    values = {"host": pack(raw(native["mixed"]))}
    controls = {}

    def edge(name, v, a, b, last=False):
        values[name] = pack(raw(v["mixed"]))
        if last:
            turns = lattice.rotate(a, b)
            x = torch.stack(
                [(y.double() - a.double()) for y in (b, turns["plus"], turns["minus"])],
                dim=1,
            )
            gram = (x @ x.transpose(1, 2)).tolist()
        else:
            turns, gram = g.s.rotate(a, b)
        head = raw if last else logits
        controls[name] = {"gram": gram, **{s: pack(head(v)) for s, v in turns.items()}}

    for name, v in zip(p.MASKS, rows[1:], strict=True):
        edge(name, v, v["state"], native["state"])
    for name, v in extra.items():
        edge(name, v, v["state"], native["state"])
    for name, v in cuts.items():
        dim = "mixed" if name == "mixed" else "state"
        edge(name, v, target[dim], v[dim], dim == "mixed")
    return {"scores": values, "controls": controls, "geometry": geo}


class Experiment(palm.Experiment):
    masks = tuple(range(16))

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        routes = {}
        for name, columns in p.columns(i).items():
            route = path.Route(layer, mixer, refs[0], columns)
            data = compare(route, refs, pack, logits, raw)
            check(data["scores"]["host"] == pack(initial), "original readout")
            routes[name] = data
        return {"routes": routes}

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
            and (ids + peer(ids) == (66 if i < 16 else 68)).all()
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

            truth = ids if i % 2 else first
            top = initial.float().topk(2).indices
            rival = torch.where(top[:, 0] == truth, top[:, 1], top[:, 0])
            check((rival != truth).all(), "frozen competitor")
            rec["rival"] = rival.tolist()

            def pack(v):
                scores = yew.pack(v, first)
                frozen = v.gather(1, rival[:, None]).flatten().tolist()
                return [
                    row + [score] for row, score in zip(scores, frozen, strict=True)
                ]

            def apply(tail, attn=base):
                out, b = capture(tail, attn)
                check(out[:, :-1].equal(clean[:, :-1]), "frozen prefix")
                return b

            before = {key: v.clone() for key, v in base.items()}

            other = peer(x)

            donor = pine.interchange(base)
            refs = [base]
            check(self.masks[0] == 0, "host first")
            for mask in self.masks[1:]:
                tail = path.swap(x, mask)
                check(path.swap(tail, mask).equal(x), "subset undo")
                changed = apply(tail)
                check(changed["attention"].equal(base["attention"]), "attention fixed")
                refs.append(changed)
            check(path.swap(x, 15).equal(other), "joint donor")
            rec.update(self.measure(layer, mixer, i, refs, pack, logits, raw, initial))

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
                and (i != 31 or pine.fir.oak.fit.digest(saved.ex.down) == self.hashes),
                "matrices",
            )
            print("verified frames", i + 1, flush=True)


@torch.inference_mode()
def run(dest, packed, source, folder, job, *, trial=Experiment, plan=p, key="plum"):
    study = trial(source, g.iris.r.data()["AC"], dest, job)
    hashes, _, _ = pine.fir.oak.p.old.old.old.selection(p.ROOT)

    def operate(layer, slots):
        check(pine.old.alder.s.verify(layer, source) == hashes, "original 38")

        def build(x, ids, index):
            return {plan.NATIVE: x, plan.FULL: peer(x)}, {"restored": hashes}

        for i, t in enumerate(slots):
            g.s.early(layer, t, i, plan, build)
            t["frame"] = i
        check(pine.old.alder.s.verify(layer, source) == hashes, "38 undo")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", study.late),
    ):
        g.base.execute(
            plan,
            dest,
            packed,
            source,
            job,
            key,
            plan.PLAN["index"],
            "lattice",
            operate,
            groups=len(plan.PANELS),
        )


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
