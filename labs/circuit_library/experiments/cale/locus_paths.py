"""Advance matrix copies, paired location controls and matched key decomposition."""

import torch

from experiments.cale import lab_plan, limb_gpu, preflight
from experiments.cale import lab_stream as st
from experiments.cale import locus_data as data
from experiments.cale import locus_ops as ops
from experiments.cale import locus_plan as p
from experiments.cale.causal_stats import check


def authorize(folder, job):
    gate = preflight.read(p.ROOT / "locus-native.json")
    check(gate["eligible"] and lab_plan.digest(gate) == data.NATIVE_HASH, "native gate")
    baselines, hashes = data.load(folder.parent, "base")
    check(hashes == gate["hashes"], "native changed")
    seed = next(k for k, v in p.SEEDS.items() if v == folder.name)
    return baselines[seed][job::3]


def equal(x, y):
    return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


class Trial:
    def __init__(self, states, info):
        self.info = info
        self.depth = 24
        self.weights = {"clean": states}
        self.paths = {}
        self.log = {}

    def advance(self, layer, i, copies):
        check(i == self.depth + 1 and (copies is not None) == (i in p.SITES), "layer")
        self.depth = i
        clean = self.weights["clean"]
        if i == 27:
            self.weights = dict.fromkeys(p.WEIGHTS, clean)
            self.paths = {"pass": {"base": clean["l"]}, "cut": {"base": clean["u1"]}}
        for tag, states in self.weights.items():
            with ops.variant(layer, copies, tag):
                self.weights[tag] = {
                    k: st.forward(layer, limb_gpu.context(self.info, k), h).cpu()
                    for k, h in states.items()
                }
        if i < 27:
            return
        for a, b in (
            ("clean", "restore"),
            ("clean", "undo_all"),
            ("erase.all", "swap_all"),
        ):
            check(equal(self.weights[a], self.weights[b]), "full weight replay")
        meta = self.info["0"]
        for m, src, dst in (("pass", "l", "u1"), ("cut", "u1", "l")):
            reference = self.weights["clean"][src]
            old = self.paths[m]
            if i in p.SITES:

                def cross(h, src=src, dst=dst, reference=reference):
                    return ops.projections(
                        layer, meta, h, clean[dst], clean[src], reference, i == 31
                    )

                if i == 31:
                    new, self.log[m] = cross(old["base"])
                else:
                    new = {k: cross(h) for k, h in old.items()}
            else:
                new = {k: st.forward(layer, meta, h).cpu() for k, h in old.items()}
            check(
                all(
                    torch.equal(x[:, : p.U + 1], reference[:, : p.U + 1])
                    for x in new.values()
                ),
                "prefix to U",
            )
            if i >= 31:
                check(
                    torch.equal(new["full"], new["both"])
                    and torch.equal(new["undo"], new["value"]),
                    "readout replay",
                )
            self.paths[m] = new

    def finish(self, decode, prior):
        check(self.depth == 39, "depth")
        w = {
            tag: {k: decode(k, h) for k, h in z.items()}
            for tag, z in self.weights.items()
        }
        paths = {
            m: {k: decode("l", h) for k, h in z.items()} for m, z in self.paths.items()
        }
        r = {"weights": w, "paths": paths, "diagnostics": self.log}
        data.replay(r, prior)
        return r
