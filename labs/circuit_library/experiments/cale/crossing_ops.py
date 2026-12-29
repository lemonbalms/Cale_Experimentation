"""Use the frozen 250 operators in fresh runs and audit every path at all three sites."""

from contextlib import contextmanager

import torch

from experiments.cale import crossing_data as data
from experiments.cale import crossing_plan as p
from experiments.cale import lab_plan, preflight, readmap_gpu
from experiments.cale import lab_stream as st
from experiments.cale import locus_permute as algebra
from experiments.cale import locus_redirect_gpu as gpu
from experiments.cale.causal_stats import check
from experiments.cale.locus_ops import splice

GATE = "e6b02f244eec71c3dab0cfb30a0712edf325d6e5158db4f14b0edc9d24862cb9"


def authorize(folder, job):
    gate = preflight.read(p.ROOT / "crossing-native.json")
    check(gate["eligible"] and lab_plan.digest(gate) == GATE, "not authorized")
    scores, hashes = data.baseline(folder.parent)
    check(gate["hashes"] == hashes, "changed baseline")
    seed = next(s for s, name in p.SEEDS.items() if name == folder.name)
    return scores[seed][job::3]


@contextmanager
def replace(layer, copies, tag, n):
    if copies is None or tag == "clean":
        yield
        return
    name, where = tag.rsplit(".", 1)
    edited = copies[name]
    if where == "all":
        with readmap_gpu.override(layer, edited):
            yield
        return
    seen = 0

    def hook(_, args, z):
        nonlocal seen
        seen += 1
        return splice(z, edited(*args), where)

    handle = layer.self_attn.v_proj.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    check(seen == n, "position calls")


def same(x, y):
    return x.keys() == y.keys() and all(
        torch.equal(a, b) for k in x for a, b in zip(x[k], y[k], strict=True)
    )


class Branches:
    def __init__(self, folder, phase, job):
        self.prior = authorize(folder, job)
        self.source = p.reference()
        self.full = phase == "full"
        self.tags = data.tags(phase)
        self.sites = {}
        self.depth = 26
        self.spaces, fit = readmap_gpu.calibrated(folder.parent)
        check(fit == p.old.FIT, "fit")
        self.ops = p.pilot.arithmetic()
        self.centers = {
            i: algebra.prototypes(algebra.training(folder.parent, i))
            for i in p.old.SITES
        }

    def advance(self, i, layer, meta, native):
        check(i == self.depth + 1, "layer sequence")
        self.depth = i
        if i == 27:
            self.states = dict.fromkeys(self.tags, native)
        copies = None
        original = layer.self_attn.v_proj if i in p.old.SITES else None
        if original is not None:
            copies, record = gpu.construct(
                original,
                self.centers[i],
                self.spaces[i],
                self.ops["sites"][str(i)]["rows"],
            )
            check(record == self.source[str(i)], "matrices")
            self.sites[str(i)] = record

        def step(tag, items):
            with replace(layer, copies, tag, sum(map(len, items.values()))):
                return {
                    k: [
                        st.forward(layer, b, x).cpu()
                        for b, x in zip(meta[k], v, strict=True)
                    ]
                    for k, v in items.items()
                }

        for tag, items in self.states.items():
            result = step(tag, items)
            if copies is not None and self.full:
                # Recompute every edited layer in the duplicate branches. Once identical,
                # the deterministic unedited suffix to the next site is shared.
                if tag == "clean":
                    for word in p.MAPS:
                        check(
                            same(result, step(word + ".restore.all", items)),
                            "restored state",
                        )
                elif tag.endswith(".write.all"):
                    check(
                        same(result, step(tag[:-3] + "swap_all", items)), "all outputs"
                    )
            self.states[tag] = result
        if original is not None:
            check(
                layer.self_attn.v_proj is original
                and readmap_gpu.fingerprint(original.weight)
                == self.source[str(i)][p.MAPS[0] + ".restore"],
                "source altered",
            )

    def finish(self, decode, blocks):
        check(self.depth == 39 and self.sites == self.source, "depth or identity")
        rows = [
            {tag: decode(k, states[k]) for tag, states in self.states.items()}
            for k in blocks
        ]
        for row, base in zip(rows, self.prior, strict=True):
            check(row["clean"] == base, "score replay")
        return {
            "rows": rows,
            "gate": GATE,
            "matrices": self.sites,
            "replayed": list(p.old.SITES) if self.full else [],
        }
