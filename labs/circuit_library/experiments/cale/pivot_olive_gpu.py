"""Swap in saved shared channels and intervene on the four streams feeding them."""

import json
import time
from unittest.mock import patch

import torch

from experiments.cale import full
from experiments.cale import pivot_olive as p
from experiments.cale import pivot_olive_mount as mount
from experiments.cale import pivot_palm_gpu as palm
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
    direction = (34 - ids.double())[:, None]
    return (diff * direction * gain * (reader @ W.double())).cpu().sum(0).tolist()


class Experiment(palm.Experiment):
    def screen_bd(self, i, ref, W, reader, ids, rec):
        if i % 2:
            rec["rank"] = rank(ref, reader, W, ids)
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
            print("selected", self.selected["BD"], flush=True)

    def paths(self, expert, base, sources, score, rec):
        W = expert.down_proj.weight

        def hidden(v):
            shared = edges.project(v, W)
            return base["z"] + palm.write(
                base["routed"], shared, base["gate"], base["mlp_gain"]
            )

        scores, controls = {}, {}

        def edge(name, x, y):
            turns, gram = g.s.rotate(x, y)
            controls[name] = {"gram": gram, **{k: score(v) for k, v in turns.items()}}

        b = base["mid"]
        a = peer(b)
        end, start = hidden(b), hidden(a)
        scores.update(start=score(start), end=score(end))
        check(scores["end"] == rec["native"], "unmodified end")
        edge("full", start, end)
        for name, cols in self.selected.items():
            zero = b.clone()
            zero[:, cols] = 0
            only = edges.swap(a, b, cols)
            rest = edges.swap(b, a, cols)
            check(
                edges.swap(rest, only, cols).equal(b)
                and edges.swap(only, rest, cols).equal(a),
                "channel undo",
            )
            variants = {"only": only, "except": rest, "zero": zero}
            if name.endswith(("one", "rest")):
                variants.update({k: edges.swap(b, v, cols) for k, v in sources.items()})
            states = {"start": start, "end": end}
            for key, val in variants.items():
                y = hidden(val)
                scores[name + "." + key] = score(y)
                states[key] = y
                if key in p.SOURCES:
                    edge(name + "." + key, y, end)
            for key, (lo, hi) in p.EDGES.items():
                edge(name + "." + key, states[lo], states[hi])
        rec.update(selected=self.selected, values=scores, controls=controls)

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
            and (ids + peer(ids) == (66 if 8 <= i < 24 else 68)).all()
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

            reader = head.weight[33].double() - head.weight[35].double()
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
            expert = layer.mlp.shared_expert
            donor = pine.interchange(base)
            if i < 8:
                self.screen_bd(i, base, expert.down_proj.weight, reader, ids, rec)
            else:
                if i == 8:
                    self.units = {}
                    for name in ("AC", "BD"):
                        cols = sorted(self.selected[name])
                        digest, weights = mount.artifact(
                            self.folder, self.job, name, expert, cols
                        )
                        self.units[name] = (digest, mount.Split(expert, cols, weights))
                rec["artifacts"] = {k: v[0] for k, v in self.units.items()}

                def replay():
                    h = t["states"]["clean"].clone()
                    h[:, -1] = x
                    return w.g.st.forward(layer, t["b"][0], h)

                rec["mounts"] = {
                    name: mount.measure(
                        layer.mlp,
                        branch,
                        replay,
                        clean,
                        initial,
                        logits,
                        lambda z: yew.pack(z, first),
                    )
                    for name, (_, branch) in self.units.items()
                }
                sources = {"attn": apply(x, donor)["mid"], "all": apply(other)["mid"]}
                for j in range(4):
                    changed = x.clone()
                    sl = slice(2048 * j, 2048 * (j + 1))
                    changed[:, sl] = other[:, sl]
                    sources[f"s{j}"] = apply(changed)["mid"]
                self.paths(expert, base, sources, score, rec)
                for k in self.units:
                    check(
                        rec["mounts"][k]["cut"]["packed"] == rec["values"][k + ".zero"],
                        "cut matches path",
                    )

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
    study.folder = folder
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
            "olive",
            493,
            "lattice",
            operate,
            groups=len(p.PANELS),
        )


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
