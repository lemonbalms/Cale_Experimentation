"""Separate paired residual transfer from normalization, gates and output rows."""

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_beacon_gpu as beacon
from experiments.cale import pivot_pecan as p
from experiments.cale import pivot_quince_gpu as last
from experiments.cale.causal_stats import check

prior, mix = last.prior, last.mix


def exchanges(x, vector):
    direction = prior.g.axis(vector)
    full = prior.path.swap(x, 13)
    delta = full.double() - x.double()
    displacement = (delta @ direction)[:, None] * direction
    core = (x.double() + displacement).to(x.dtype)
    rest = (full.double() - displacement).to(x.dtype)

    def select(y, mask):
        return torch.cat(
            [
                b if mask & (1 << j) else a
                for j, (a, b) in enumerate(
                    zip(x.chunk(4, 1), y.chunk(4, 1), strict=True)
                )
            ],
            1,
        )

    check(prior.path.swap(core, 13).equal(rest), "complement at native precision")
    check(core.equal(select(core, 5)), "rank-one support")
    return {
        "core": core,
        "zero": select(core, 1),
        "two": select(core, 4),
        "three": select(full, 8),
        "plus3": prior.path.swap(core, 8),
        "rest": rest,
        "full": full,
        "cut": rest,
    }


def controls(start, target):
    turns = prior.lattice.rotate(
        start.unflatten(-1, (4, -1)), target.unflatten(-1, (4, -1)), ordered=False
    )
    variants = {"actual": target, **{k: t.flatten(-2) for k, t in turns.items()}}
    check(tuple(variants) == p.VARIANTS, "signed rotations")
    d = torch.stack([z.double() - start.double() for z in variants.values()], 1)
    streams = d.unflatten(-1, (4, -1)).transpose(1, 2)
    return variants, (streams @ streams.transpose(-1, -2)).tolist()


def grid(a, b, weights, actual, cross):
    tensors = {
        "host": a["z"] + a["write"],
        "skip": b["z"] + a["write"],
        "write": a["z"] + b["write"],
        "joint": b["z"] + b["write"],
    }
    result = {k: actual(z) for k, z in tensors.items()}
    if cross:
        start, stop = (mix.parts(tensors[k], weights) for k in ("host", "skip"))
        for m in range(8):
            z = mix.cross(start, stop, weights[0], m)
            if m in (0, 7):
                check(z.equal(result["skip" if m else "host"]), "mixer endpoints")
            else:
                result[f"m{m}"] = z
    return result


def reader(head, pair, vector, file, first, states, scores, raw, pack):
    idx = torch.tensor([ord(k) - 33 for k in pair], device=head.weight.device)
    rows = head.weight.index_select(0, idx)
    if first:
        check(not file.exists(), "fresh row snapshot")
        save_file({"rows": rows.cpu()}, str(file))
    restored = load_file(str(file))["rows"].to(rows.device)
    check(restored.equal(rows), "saved reader")
    edits, detail = beacon.variants(rows, beacon.predicted(vector))
    originals = {k: raw(states[k]) for k in p.STATES}
    try:
        for which, suffix in zip(p.VARIANTS, ("", "_plus", "_minus"), strict=True):
            change = edits["erase" + suffix]
            head.weight.index_copy_(0, idx, change)
            check(head.weight.index_select(0, idx).equal(change), "row installation")
            for key, before in originals.items():
                y = raw(states[key])
                scores["reader." + which + "." + key] = pack(y)
                y.index_copy_(1, idx, before.index_select(1, idx))
                check(y.equal(before), "untouched logits")
    finally:
        head.weight.index_copy_(0, idx, restored)
    check(
        rows.equal(head.weight.index_select(0, idx))
        and all(raw(states[k]).equal(before) for k, before in originals.items()),
        "full logits after disk restoration",
    )
    return {
        "gram": detail["gram"]["erase"],
        "before": detail["projection"],
        "after": detail["after"]["erase"],
    }


class Experiment(prior.Experiment):
    masks = p.MASKS

    def late(self, layer, lm, head, t):
        self.slot, self.head = t, head
        try:
            super().late(layer, lm, head, t)
        finally:
            self.slot = self.head = None

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        host, donor = refs
        t = self.slot
        if i == 0:
            self.mix = mix.parameters(mixer)[0]
            self.vectors = prior.g.iris.r.data()
        pair = p.PANELS[i // 8][:2]
        vector = torch.tensor(
            self.vectors[pair], device=initial.device, dtype=torch.float64
        )
        x = t["tails"][p.NATIVE].to(initial.device)
        targets = exchanges(x, vector)

        def apply(tail):
            h = t["states"]["clean"].clone()
            h[:, -1] = tail
            out, r = prior.pine.trial.capture(layer, t["b"][0], h, host)
            check(
                r["attention"].equal(host["attention"])
                and out[:, -1].equal(r["z"] + r["write"]),
                "attention and endpoint",
            )
            return out, r

        clean, base = apply(x)
        check(all(base[k].equal(host[k]) for k in ("z", "write")), "host replay")

        def actual(x):
            return mixer(x[:, None])[:, 0]

        routes = {}
        for name, tail in targets.items():
            start = targets["full"] if name == "cut" else x
            turns, gram = controls(start, tail)
            scores = {"host": pack(initial)}
            route = {"scores": scores, "controls": {}, "streams": gram}
            for variant, changed in turns.items():
                out, b = apply(changed)
                check(out[:, :-1].equal(clean[:, :-1]), "unchanged prefix")
                if name == "full" and variant == "actual":
                    check(
                        all(b[k].equal(donor[k]) for k in ("z", "write")), "full replay"
                    )
                states = grid(host, b, self.mix, actual, name in p.MIXED)
                for k, z in states.items():
                    if k != "host":
                        scores[variant + "." + k] = pack(raw(z))
                if name in p.MIXED and variant == "actual":
                    filename = self.dest.parent / f"pecan-{pair}-{self.job}.safetensors"
                    route["reader"] = reader(
                        self.head,
                        pair,
                        vector,
                        filename,
                        i % 16 == 0 and name == "core",
                        states,
                        scores,
                        raw,
                        pack,
                    )
            routes[name] = route
        check(
            tuple(routes) == tuple(p.PATHS)
            and logits(host["z"] + host["write"]).equal(initial),
            "native restored",
        )
        if i == 31:
            check(
                all(
                    a.equal(b)
                    for a, b in zip(self.mix, mix.parameters(mixer)[0], strict=True)
                ),
                "unchanged mixer",
            )
        return {"routes": routes}


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="pecan",
    )
