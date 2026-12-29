"""Reuse K,V at one causal position across suffixes. Verify each full transfer."""

import torch

from experiments.cale import duet_head as head
from experiments.cale import duet_ops as op
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


class Transfers:
    def __init__(self, x, y, info, paths, layers):
        check(torch.equal(op.splice(x, y), y), "different background")
        check(tuple(sorted(set(layers))) == layers, "attention order")
        self.info = info
        self.paths = paths
        self.layers = layers
        self.depth = 0
        self.states = {"pass": {"": x}, "cut": {"": y}}
        check(all(len(t) == len(layers) for t in paths.values()), "path length")
        check(
            "0" * len(layers) in paths.values() and "u" * len(layers) in paths.values(),
            "required replays",
        )

    def cross(self, i, layer, controls):
        d = self.depth
        check(i == self.layers[d], "projection order")
        blank = "0" * d
        anchors = {m: states[blank] for m, states in self.states.items()}
        refs = {m: head.run_layer(layer, self.info, h) for m, h in anchors.items()}
        updated = {}
        for mode, other in (("pass", "cut"), ("cut", "pass")):
            normal, raw = refs[mode]
            donor = refs[other][1]
            check(
                all(not torch.equal(raw[k], donor[k]) for k in ("k", "v")),
                "equal projections",
            )
            specs = {
                "k": (donor, "k"),
                "v": (donor, "v"),
                "b": (donor, "b"),
                "u": (donor, "undo"),
            }
            if controls:
                extra = controls(i, mode, raw, donor)
                check(not set(extra).intersection((*specs, "0")), "duplicate control")
                specs.update(extra)
            states = {}
            for prefix, h in self.states[mode].items():
                options = dict.fromkeys(
                    t[d] for t in self.paths.values() if t[:d] == prefix
                )
                for symbol in options:
                    if symbol == "0":
                        v = (
                            normal
                            if prefix == blank
                            else st.forward(layer, self.info, h).cpu()
                        )
                    else:
                        inject, mask = specs[symbol]
                        v, seen = head.run_layer(layer, self.info, h, inject, mask)
                        check(
                            all(torch.equal(seen[k], raw[k]) for k in ("k", "v")),
                            "suffix leaked into source",
                        )
                        if symbol == "b":
                            alt, truth = head.run_layer(
                                layer, self.info, op.splice(h, anchors[other])
                            )
                            suffix = slice(op.U + 1, None)
                            check(
                                torch.equal(v[:, suffix], alt[:, suffix])
                                and torch.equal(
                                    seen["o"][:, suffix], truth["o"][:, suffix]
                                ),
                                "full transfer",
                            )
                    states[prefix + symbol] = op.splice(v, normal)
            updated[mode] = states
        self.states = updated
        self.depth += 1

    def advance(self, i, layer, controls=None):
        if i in self.layers:
            self.cross(i, layer, controls)
        else:
            for states in self.states.values():
                for key, h in states.items():
                    states[key] = st.forward(layer, self.info, h).cpu()
        for states in self.states.values():
            ref = states["0" * self.depth]
            check(
                all(
                    torch.equal(v[:, : op.U + 1], ref[:, : op.U + 1])
                    for v in states.values()
                ),
                "changed receiver",
            )
            check(torch.equal(states["u" * self.depth], ref), "undo failed")

    def finish(self):
        check(self.depth == len(self.layers), "incomplete")
        return {
            f"{m}.{name}": states[path]
            for m, states in self.states.items()
            for name, path in self.paths.items()
        }
