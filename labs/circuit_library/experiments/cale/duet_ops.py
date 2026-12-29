"""At a crossing boundary only the first closing bracket is read from the donor."""

import torch

from experiments.cale import duet_route as route
from experiments.cale import lab_stream as st
from experiments.cale import limb_ops as op
from experiments.cale.causal_stats import check

U = op.U


def splice(x, source):
    check(
        x.shape == source.shape
        and x.dtype == source.dtype
        and torch.equal(x[:, :U], source[:, :U]),
        "earlier dependency",
    )
    y = x.clone()
    y[:, U] = source[:, U]
    return y


class Routes:
    def __init__(self, x, y, paths):
        check(
            x.shape[:2] == (1, 94) and torch.equal(splice(x, y), y),
            "start must differ only at U",
        )
        check(
            paths["l"] == route.LOW
            and paths["u1"] == route.HIGH
            and all(len(v) == 15 for v in paths.values()),
            "schedule",
        )
        self.paths = paths
        self.nodes = {"": x}
        self.anchors = {"0": x, "1": y}
        self.undo = {"0": x.clone(), "1": y.clone()}
        self.depth = 0

    def advance(self, i, forward, extra=None):
        check(i == 25 + self.depth, "out of order")
        n = self.depth + 1
        sources = self.anchors.copy()
        if extra:
            check(not (set(sources) & set(extra)), "changed endpoint")
            sources.update(extra)
        prefixes = dict.fromkeys(t[:n] for t in self.paths.values())
        nodes = {}
        for key in prefixes:
            tag = key[-1]
            base = self.nodes[key[:-1]]
            z = splice(base, sources[tag])
            nodes[key] = forward(z)
        endpoints = {k: nodes[k * n] for k in ("0", "1")}
        for key, out in nodes.items():
            if key[-1] in endpoints:
                check(
                    torch.equal(out[:, : U + 1], endpoints[key[-1]][:, : U + 1]),
                    "prefix through U",
                )
        for k, other in (("0", "1"), ("1", "0")):
            state = self.undo[k]
            swapped = splice(state, self.anchors[other])
            restored = splice(swapped, self.anchors[k])
            check(torch.equal(state, restored), "input restoration")
            self.undo[k] = forward(restored)
            check(torch.equal(self.undo[k], endpoints[k]), "restored trajectory")
        self.anchors = endpoints
        self.nodes = nodes
        self.depth = n

    def finish(self):
        check(self.depth == 15, "truncated")
        return {k: self.nodes[v] for k, v in self.paths.items()} | {
            "undo.l": self.undo["0"],
            "undo.u1": self.undo["1"],
        }


def endpoint(layer, meta, l, plus):
    x, left = op.capture(layer, meta, l.cuda())
    r = plus[:, U : U + 1].cuda()
    y = x.clone()
    y[:, U : U + 1] = op.join((r, *(v[:, U : U + 1] for v in left[1:])))
    return x.cpu(), y.cpu()


def advance(layer, i, case):
    model, meta = case
    model.advance(i, lambda z: st.forward(layer, meta, z).cpu())
