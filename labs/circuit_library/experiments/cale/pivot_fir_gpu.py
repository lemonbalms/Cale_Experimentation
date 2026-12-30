"""Recompute pre-multiplication cues and restore individual live edges in layer 39."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_beech_gpu as old
from experiments.cale import pivot_fir as p
from experiments.cale.causal_stats import check

g, w, trial, oak = old.g, old.w, old.trial, old.oak
IDX = list(p.IDS)


def inputs(x):
    return torch.stack([x[k][:, IDX] for k in ("act", "up")], -1)


def apply(base, delta):
    a = (base.double() + delta).to(base.dtype)
    return a, a[..., 0] * a[..., 1]


def graft(mid, product, name):
    ids = p.old.MASKS[name]
    return old.install(mid, product[:, [IDX.index(i) for i in ids]], ids)


def starts(x, y, d, a):
    return {
        "self": x,
        "other": y,
        "direct": d,
        "attention": a,
        "act": torch.stack([y[..., 0], x[..., 1]], -1),
        "up": torch.stack([x[..., 0], y[..., 1]], -1),
    }


def read_change(read, start, end, rotations, res=None):
    # For products start/end are MLP writes. Repair rotates the whole output.
    def observe(h):
        return read.observe(h if res is None else res + h)

    z = {"logits": observe(end)}
    if rotations:
        turns, gram = g.s.rotate(start, end)
        z.update(gram=gram, rotated={k: observe(v) for k, v in turns.items()})
    return z


def crossover(left, right, d, a):
    read, x, dx, rec, _ = left
    _, y, dy, _, _ = right
    check(read.first.equal(right[0].first), "cue pairing")
    rec["bases"] = {"direct": old.operands(d), "attention": old.operands(a)}
    base = starts(inputs(x), inputs(y), inputs(d), inputs(a))
    grid = {}
    for b, f in p.CELLS:
        _, prod = apply(base[b], 0.0)
        start = read.replay(x, graft(x["mid"], prod, f))[0]
        slot = {"base": read.observe(x["z"] + start)}
        if b == "self":
            check(
                start.equal(x["write"]) and slot["base"] == read.native,
                "unchanged start",
            )
        for q, delta in (("self", dx), ("other", dy)):
            for k, change in delta.items():
                operands, v = apply(base[b], change)
                end = read.replay(x, graft(x["mid"], v, f))[0]
                result = read_change(read, start, end, k == "pulse", x["z"])
                result["product"] = v.float().tolist()
                result["inputs"] = operands.float().tolist()
                slot[q + "." + k] = result
        grid[b + "." + f] = slot
    rec["cells"] = grid
    check(read.observe(read.origin) == read.native, "cue restoration")


def repairs(read, live, ref, rotations):
    # bit 0 selects clean residual input, bit 1 selects clean attention write
    x = read.x
    origin = live["z"] + live["write"]

    def measure(h):
        return read_change(read, origin, h, rotations)

    data = {}
    for i, z in enumerate(ref):
        for j, m in enumerate(ref):
            h = z["z"] + m["write"]
            key = f"z{i}m{j}"
            # z0m0 is an unchanged check; preserve the gram for every other arm.
            data[key] = read_change(read, origin, h, rotations and (i, j) != (0, 0))
    check(data["z3m3"]["logits"] == read.native, "full repair")
    for k in p.FACTORS:
        v = graft(live["mid"], x["mid"][:, IDX], k)
        data[k] = measure(live["z"] + read.replay(live, v)[0])
    hybrid = old.install(x["mid"], live["mid"][:, IDX], IDX)
    shared = trial.write(live, x["shared"], x["gate"])
    routed = trial.write({**live, "routed": x["routed"]}, live["shared"], live["gate"])
    writes = {
        "shared": shared,
        "routed": routed,
        "gain": w.product(live["mlp"], x["mlp_gain"]),
        "content": w.product(x["mlp"], live["mlp_gain"]),
        "except_pair": read.replay(x, hybrid)[0],
    }
    for k, v in writes.items():
        data[k] = read_change(read, origin, live["z"] + v, rotations)
    check(
        tuple(data) == p.REPAIR
        and read.replay(live, live["mid"])[0].equal(live["write"]),
        "live writes",
    )
    return data


def decoder_rows(rows, undo):
    # 453 stores seven rows. 473 reads a named subset in a different order.
    bank = {
        key: (row, saved)
        for key, row, saved in zip(oak.p.EDITS, rows, undo, strict=True)
    }
    return {key: bank[key] for key in p.EDITS}


class Experiment(old.Experiment):
    def late(self, layer, lm, head, t):
        i = t["frame"]
        check(self.turn == i, "cue order")
        self.turn += 1
        if not i:
            self.matrices = trial.verify(layer, self.source)
        dev = head.weight.device
        check(oak.fit.digest(head.weight[34]) == self.info["row"], "clean C")
        edits = decoder_rows(self.rows.to(dev), self.undo.to(dev))
        first = t["b"][0]["x"][:, 40].long().to(dev)
        saved = layer.mlp.experts
        layer.mlp.experts = w.prior.ReusePrefix(saved)
        rec = t["record"]
        try:

            def capture(tail, donor=None):
                h = t["states"]["clean"].clone()
                h[:, -1] = tail
                return trial.capture(layer, t["b"][0], h, donor)

            native = t["tails"][p.NATIVE]
            clean, x = capture(native)

            def branch(tail, donor=None):
                y, z = capture(tail, donor)
                check(y[:, :-1].equal(clean[:, :-1]), "clean prefix")
                return z

            read = old.Readout(layer, lm, head, first, x, edits)
            rec.update(
                calibration=self.info,
                matrices=self.matrices,
                columns=read.columns,
                native=read.native,
                operands=old.operands(x),
                changes={},
                repair={},
            )
            delta = {}
            for k in p.SOURCES:
                b = branch(t["held"][k])
                rec["changes"][k] = old.operands(b)
                delta[k] = inputs(b).double() - inputs(x).double()
                check(
                    apply(inputs(x), delta[k])[1].equal(b["mid"][:, IDX]),
                    "held endpoint",
                )
                tail = t["tails"][k]
                live = branch(tail)
                ref = (live, branch(native, live), branch(tail, x), x)
                rec["repair"][k] = repairs(read, live, ref, k == "pulse")
            here = (read, x, delta, rec, native)
            if i % 2 == 0:
                self.previous = here
            else:
                prior = self.previous
                # Whole attention is clamped, so the preceding prefix cannot enter
                # the last token's MLP. Compute both crossed baselines on this batch.
                d = branch(prior[4], x)
                a = branch(native, prior[1])
                crossover(here, prior, d, a)
                crossover(prior, here, a, d)
                self.previous = None
            restored, z = capture(native)
            check(
                restored.equal(clean)
                and all(z[k].equal(v) for k, v in x.items())
                and read.replay(x, x["mid"])[0].equal(x["write"]),
                "layer 39 restoration",
            )
        finally:
            layer.mlp.experts = saved
        del t["held"]
        w.late_native(layer, lm, head, t)
        if i % 2 == 0:
            self.previous = (*self.previous[:3], t["out"], native)
        if i % 4 == 3:
            check(trial.verify(layer, self.source) == self.matrices, "39 matrices")
            print("verified frames", i + 1, flush=True)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    old.alder.wide.frozen(folder)
    exp = Experiment(source, folder)
    decoder_rows(exp.rows, exp.undo)
    vectors = g.iris.r.data()
    hashes, _, _ = oak.p.old.old.old.selection(p.ROOT)

    def operate(layer, slots):
        check(old.alder.s.verify(layer, source) == hashes, "original 38")

        def pulse(x, other, u):
            return {
                "pulse": torch.full(
                    (len(x),), 36.0, device=x.device, dtype=torch.float64
                )
            }

        with patch.object(old, "p", p), patch.object(old, "doses", pulse):
            old.prepare(layer, slots, vectors["AC"], hashes)
        check(old.alder.s.verify(layer, source) == hashes, "undo 38")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", exp.late),
    ):
        g.base.execute(p, dest, packed, source, job, "fir", 473, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
