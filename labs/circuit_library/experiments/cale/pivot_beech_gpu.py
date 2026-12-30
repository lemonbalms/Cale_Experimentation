"""Cross two product changes, dose and question, with actual decoder readout."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_beech as p
from experiments.cale import pivot_juniper_gpu as trial
from experiments.cale import pivot_mixer_gpu as m
from experiments.cale.causal_stats import check

g, w, oak, alder = trial.g, trial.w, trial.oak, trial.alder
IDX = list(p.IDS)


def exchange(x, u):
    return (g.s.peer(x).double() - x.double()) @ u


def doses(x, other, u):
    unit = torch.full((len(x),), 36.0, device=x.device, dtype=torch.float64)
    return {
        "pulse": unit,
        "reverse": -unit,
        "core": exchange(x, u),
        "cross": exchange(other, u),
    }


def prepare(layer, slots, axis, proof):
    pristine = [t["states"]["clean"][:, -1].clone() for t in slots]
    for i, t in enumerate(slots):

        def build(x, ids, index, i=i, t=t):
            check(i == index and x.cpu().equal(pristine[i].cpu()), "input snapshot")
            twin = slots[i ^ 1]["b"][0]["x"]
            actual = t["b"][0]["x"]
            check(
                (actual[:, 40:56] == twin[:, 40:56]).all()
                and ((ids == 32) | (ids == 34)).all()
                and (g.s.peer(ids) != ids).all(),
                "same host",
            )
            u = g.axis(torch.tensor(axis, device=x.device, dtype=torch.float64))
            check(abs(float(u.norm()) - 1.0) < 1.0e-9, "unit")
            out = {p.NATIVE: x, p.FULL: g.s.peer(x)}
            record = {"restored": proof, "steps": {}, "turns": {}}
            for k, step in doses(x, pristine[i ^ 1].to(x.device), u).items():
                y = (x.double() + step[:, None] * u).to(x.dtype)
                moved = (y.double() - x.double()) @ u
                out[k] = y
                turns, gram = g.s.rotate(x, y)
                out.update({k + "." + q: v for q, v in turns.items()})
                record["steps"][k] = torch.stack((step, moved), 1).tolist()
                record["turns"][k] = gram
            return out, record

        with patch.object(w.p, "SOURCES", p.SOURCES):
            w.early(layer, t, i, p, build)
        t["frame"] = i


def install(mid, values, ids):
    out = mid.clone()
    out[:, ids] = values
    back = out.clone()
    back[:, ids] = mid[:, ids]
    check(back.equal(mid), "product restoration")
    return out


def transfer(mid, delta):
    return install(mid, (mid[:, IDX].double() + delta).to(mid.dtype), IDX)


def operands(state):
    return (
        torch.stack([state[k][:, IDX] for k in ("act", "up", "mid")], -1)
        .float()
        .tolist()
    )


class Readout:
    def __init__(self, layer, lm, head, first, x, edits):
        self.proj = layer.mlp.shared_expert.down_proj
        self.mixer = lm.hyper_connection_mixer
        self.weights, _, _ = m.parameters(self.mixer)
        self.head, self.first, self.x, self.edits = head, first, x, edits
        plain = head.weight[34].double()
        self.directions = torch.stack(
            (plain, plain - edits["protected"][0].double()), 1
        )
        self.origin = x["z"] + x["write"]
        self.parts = m.parts(self.origin, self.weights)
        self.base = self.mix(self.origin)
        check(self.base.equal(m.blend(*self.parts, self.weights[0])), "native mixer")
        self.native = self.observe(self.origin)
        self.columns = (self.proj.weight[:, IDX].T.double() @ self.directions).tolist()

    def mix(self, h):
        return self.mixer(h[:, None])[:, 0]

    def observe(self, h):
        return alder.score(self.head, self.mix(h), self.first, self.edits)

    def replay(self, ref, mid):
        shared = alder.s.project(self.proj, mid)
        return trial.write(ref, shared, ref["gate"]), shared

    def measure(self, origin, mid, rotations=False, trace=False):
        write, shared = self.replay(origin, mid)
        out = origin["z"] + write
        result = {"logits": self.observe(out)}
        if rotations:
            nulls, gram = g.s.rotate(origin["write"], write)
            result.update(
                gram=gram,
                rotated={q: self.observe(origin["z"] + v) for q, v in nulls.items()},
            )
        if trace:
            check(origin is self.x, "native host projection")
            live = m.parts(out, self.weights)
            frozen = m.blend(live[0], self.parts[1], self.parts[2], self.weights[0])
            actual = self.mix(out)
            check(actual.equal(m.blend(*live, self.weights[0])), "actual mixer")
            values = [
                shared.double() - origin["shared"].double(),
                frozen.double() - self.base.double(),
                actual.double() - self.base.double(),
            ]
            result["projections"] = torch.stack(
                [v @ self.directions for v in values], 1
            ).tolist()
        return result

    def foreign(self, deltas):
        x = self.x
        out = {}
        for k, delta in deltas.items():
            mid = transfer(x["mid"], delta)
            realized = mid[:, IDX].double() - x["mid"][:, IDX].double()
            out[k] = {
                **self.measure(x, mid, k in p.DOSES, k in p.DOSES),
                "realized": realized.tolist(),
            }
        return out

    def own(self, b, k):
        x = self.x
        trial_set = {}
        for key, ids in p.MASKS.items():
            mid = install(x["mid"], b["mid"][:, ids], ids)
            trial_set[key] = self.measure(x, mid, k in p.DOSES, k in p.DOSES)
        trial_set["all"] = self.measure(x, b["mid"])
        trial_set["omit"] = self.measure(x, install(b["mid"], x["mid"][:, IDX], IDX))
        check(
            self.replay(x, x["mid"])[0].equal(x["write"]),
            "native product after treatment",
        )
        return trial_set


class Experiment:
    def __init__(self, source, folder):
        self.source = source
        self.rows, self.undo, self.info = oak.fit.read(folder)
        self.previous = None
        self.turn = 0

    def late(self, layer, lm, head, t):
        i = t["frame"]
        check(self.turn == i, "frame order")
        self.turn += 1
        if not i:
            self.matrices = trial.verify(layer, self.source)
        dev = head.weight.device
        check(oak.fit.digest(head.weight[34]) == self.info["row"], "C row")
        edits = {
            key: (row, undo)
            for key, row, undo in zip(
                oak.p.EDITS, self.rows.to(dev), self.undo.to(dev), strict=True
            )
        }
        first = t["b"][0]["x"][:, 40].long().to(dev)
        saved = layer.mlp.experts
        layer.mlp.experts = w.prior.ReusePrefix(saved)
        rec = t["record"]
        try:

            def capture(tail):
                h = t["states"]["clean"].clone()
                h[:, -1] = tail
                return trial.capture(layer, t["b"][0], h, None)

            clean, x = capture(t["tails"][p.NATIVE])
            read = Readout(layer, lm, head, first, x, edits)
            rec.update(
                calibration=self.info,
                matrices=self.matrices,
                columns=read.columns,
                native=read.native,
                operands=operands(x),
                changes={},
            )
            deltas = {}
            for k in p.SOURCES:
                y, b = capture(t["held"][k])
                check(y[:, :-1].equal(clean[:, :-1]), "held prefix")
                change = read.own(b, k)
                deltas[k] = b["mid"][:, IDX].double() - x["mid"][:, IDX].double()
                rec["changes"][k] = {"grid": change, "operands": operands(b)}
                if k.startswith("pulse"):
                    full, z = capture(t["tails"][k])
                    check(full[:, :-1].equal(clean[:, :-1]), "live prefix")
                    undo = install(z["mid"], x["mid"][:, IDX], IDX)
                    rec["changes"][k].update(
                        live=read.observe(full[:, -1]),
                        repair=read.measure(z, undo, k == "pulse"),
                    )
                    check(
                        read.replay(z, z["mid"])[0].equal(z["write"]),
                        "full live restored",
                    )
            if i % 2 == 0:
                self.previous = read, deltas, t
            else:
                before, prior, earlier = self.previous
                check(first.equal(before.first), "same starts")
                earlier["out"]["foreign"] = before.foreign(deltas)
                rec["foreign"] = read.foreign(prior)
                check(
                    before.observe(before.origin) == before.native, "first restoration"
                )
                self.previous = None
            restored, back = capture(t["tails"][p.NATIVE])
            check(
                restored.equal(clean)
                and all(back[k].equal(v) for k, v in x.items())
                and read.observe(read.origin) == read.native,
                "full undo",
            )
        finally:
            layer.mlp.experts = saved
        del t["held"]
        w.late_native(layer, lm, head, t)
        if i % 4 == 3:
            check(trial.verify(layer, self.source) == self.matrices, "matrix undo")
            print("verified frames", i + 1, flush=True)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    alder.wide.frozen(folder)
    exp = Experiment(source, folder)
    vectors = g.iris.r.data()
    hashes, _, _ = oak.p.old.old.old.selection(p.ROOT)

    def operate(layer, slots):
        check(alder.s.verify(layer, source) == hashes, "original 38")
        prepare(layer, slots, vectors["AC"], hashes)
        check(alder.s.verify(layer, source) == hashes, "restored 38")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", exp.late),
    ):
        g.base.execute(p, dest, packed, source, job, "beech", 469, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
