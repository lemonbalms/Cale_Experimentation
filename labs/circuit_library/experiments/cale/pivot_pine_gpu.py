"""Split layer-38 output displacements and replay the three layer-39 recipients."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_fir_gpu as fir
from experiments.cale import pivot_pine as p
from experiments.cale.causal_stats import check

old, g, w, trial = fir.old, fir.g, fir.w, fir.trial
peer = g.s.peer


def partition(delta, write, u):
    """The basis is fixed before reading a trial. The last two terms need not be orthogonal."""
    check(abs(float(u.norm()) - 1) < 1e-9, "unit axis")
    coord = delta @ u
    along = coord[:, None] * u
    wstep = write @ u
    residual = write - wstep[:, None] * u
    rest = delta - along - residual
    a = torch.stack((along, residual, rest), 1)
    check(
        torch.allclose(a.sum(1), delta, rtol=0, atol=1e-10)
        and torch.allclose(
            a[:, 1:] @ u, torch.zeros_like(a[:, 1:, 0]), rtol=0, atol=1e-9
        ),
        "component geometry",
    )
    gram = a @ a.transpose(1, 2)
    step = torch.stack([coord, wstep, delta.norm(dim=1), write.norm(dim=1)], dim=1)
    return a, {"projection": step.tolist(), "gram": gram.tolist()}


def subset(parts, mask):
    check(1 <= mask <= 7, "subset mask")
    return sum(v for i, v in enumerate(parts.unbind(1)) if mask & (1 << i))


def targets(start, stop, parts, u, dose):
    for mask, tag in enumerate(p.variants(dose), 1):
        diff = subset(parts, mask) if mask <= 7 else (36.0 * u).expand_as(start)
        x = start.double()
        ideal = x + diff
        y = ideal.to(start.dtype)
        if tag == "all":
            check(
                torch.allclose(ideal, stop.double(), rtol=0, atol=1e-9), "full endpoint"
            )
            y = stop
        realized = y.double() - x
        rounding = torch.stack(
            [diff.norm(dim=1), (realized - diff).norm(dim=1), realized @ u], 1
        )
        yield tag, y, rounding.tolist()


def prepare(layer, slots, axis, proof):
    records = []

    def gain(_, args, out):
        records.append([out[1][:, -1].clone(), out[2][:, -1].clone()])

    def mlp(_, args, out):
        z, f = records[-1]
        v = w.product(out[:, -1], f)
        records[-1] = [(z + v).cpu(), v.cpu()]

    def pulse(x, other, u):
        return {
            "pulse": torch.full((len(x),), 36.0, device=x.device, dtype=torch.float64)
        }

    with (
        patch.object(old, "p", p),
        patch.object(old, "doses", pulse),
        layer.mlp_hyper_connection.register_forward_hook(gain),
        layer.mlp.register_forward_hook(mlp),
    ):
        old.prepare(layer, slots, axis, proof)
    labels = (*p.ARMS, "undo.undo")
    check(len(records) == len(slots) * len(labels), "38 write counts")
    for i, t in enumerate(slots):
        bank = dict(
            zip(labels, records[i * len(labels) : (i + 1) * len(labels)], strict=True)
        )
        check(
            all(bank[k][0].equal(t["tails"][k]) for k in bank),
            "38 output reconstruction",
        )
        t["writes"] = {k: bank[k][1] for k in (p.NATIVE, "pulse")}
        del t["held"]


def splice(a, b):
    return {
        "sum": b["z"] + a["write"],
        "mlp": a["z"] + b["write"],
        "both": b["z"] + b["write"],
    }


def interchange(ref):
    return {k: peer(ref[k]) for k in ("attn", "attn_gain", "attention", "z", "write")}


def measure(start, stop, parts, u, dose, base, branch, score):
    out = {}
    origin = base["z"] + base["write"]

    def paths(tail):
        return splice(base, branch(tail, base))

    for tag, y, rounding in targets(start, stop, parts, u, dose):
        turns, gram = g.s.rotate(start, y)
        values = paths(y)
        controls = {k: paths(v) for k, v in turns.items()}
        data = {"rounding": rounding, "gram": gram, "paths": {}}
        for role, h in values.items():
            endpoint, z = g.s.rotate(origin, h)
            data["paths"][role] = {
                "output": score(h),
                "gram": z,
                "input_null": {s: score(v[role]) for s, v in controls.items()},
                "output_null": {s: score(v) for s, v in endpoint.items()},
            }
        out[tag] = data
    return out


class Experiment:
    def __init__(self, source, axis):
        self.source = source
        self.axis = axis
        self.next = 0

    def late(self, layer, lm, head, t):
        i = t["frame"]
        check(i == self.next, "frame order")
        self.next += 1
        if not i:
            self.matrices = trial.verify(layer, self.source)
        dev = head.weight.device
        u = g.axis(torch.tensor(self.axis, dtype=torch.float64, device=dev))
        first = t["b"][0]["x"][:, 40].long().to(dev)
        ids = t["b"][0]["x"][:, 55].long().to(dev)
        check(
            first.equal(peer(first)) and (ids + peer(ids) == 66).all(), "AC pair layout"
        )
        rec = t["record"]
        rec.update(axis=fir.oak.fit.digest(u), matrices=self.matrices, probes={})
        saved = layer.mlp.experts
        layer.mlp.experts = w.prior.ReusePrefix(saved)
        try:

            def capture(tail, attn=None):
                h = t["states"]["clean"].clone()
                h[:, -1] = tail
                return trial.capture(layer, t["b"][0], h, attn)

            def score(h):
                z = lm.hyper_connection_mixer(h[:, None])[:, 0]
                y = old.alder.a.raw(head, z)
                return old.alder.a.pack(y, first)

            native = t["tails"][p.NATIVE].to(dev)
            clean, x = capture(native)
            rec["native"] = score(clean[:, -1])

            def branch(tail, attn=None):
                y, b = capture(tail, attn)
                check(y[:, :-1].equal(clean[:, :-1]), "unchanged host prefix")
                return b

            writes = t.pop("writes")
            z0 = writes[p.NATIVE].to(dev)
            for dose in p.DOSES:
                if dose == "pulse":
                    tail = t["tails"][dose].to(dev)
                    write = writes[dose].to(dev)
                    b = branch(tail)
                else:
                    tail, write = peer(native), peer(z0)
                    matched = interchange(x)
                    b = branch(tail, matched)
                    check(
                        b["z"].equal(matched["z"])
                        and b["write"].equal(matched["write"]),
                        "natural donor replay",
                    )
                parts, meta = partition(
                    tail.double() - native.double(), write.double() - z0.double(), u
                )
                meta["damaged"] = score(b["z"] + b["write"])
                meta["insert"] = measure(native, tail, parts, u, dose, x, branch, score)
                meta["restore"] = measure(
                    tail, native, -parts, -u, dose, b, branch, score
                )
                rec["probes"][dose] = meta
            recovered, y = capture(native)
            check(
                recovered.equal(clean)
                and all(y[k].equal(v) for k, v in x.items())
                and score(recovered[:, -1]) == rec["native"],
                "39 undo",
            )
        finally:
            layer.mlp.experts = saved
        w.late_native(layer, lm, head, t)
        if i % 4 == 3:
            check(trial.verify(layer, self.source) == self.matrices, "39 matrices")
            print("verified frames", i + 1, flush=True)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    axis = g.iris.r.data()["AC"]
    trial_run = Experiment(source, axis)
    hashes, _, _ = fir.oak.p.old.old.old.selection(p.ROOT)

    def operate(layer, slots):
        check(old.alder.s.verify(layer, source) == hashes, "original 38")
        prepare(layer, slots, axis, hashes)
        check(old.alder.s.verify(layer, source) == hashes, "38 undo")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", trial_run.late),
    ):
        g.base.execute(p, dest, packed, source, job, "pine", 477, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
