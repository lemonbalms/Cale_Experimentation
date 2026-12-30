"""Isolate product inputs and output columns on a fixed arithmetic grid."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_palm_gpu as palm
from experiments.cale import pivot_teak as p
from experiments.cale.causal_stats import check

project = palm.weights.shared


def swap(a, b, columns):
    out = a.clone()
    out[:, columns] = b[:, columns]
    return out


def products(a, b, columns):
    act = swap(a["act"], b["act"], columns)
    up = swap(a["up"], b["up"], columns)
    terms = {
        "act": act * a["up"],
        "up": a["act"] * up,
        "only": act * up,
        "except": swap(b["mid"], a["mid"], columns),
    }
    check(
        terms["only"].equal(swap(a["mid"], b["mid"], columns))
        and swap(terms["only"], terms["except"], columns).equal(a["mid"])
        and swap(terms["except"], terms["only"], columns).equal(b["mid"]),
        "product identity",
    )
    return terms


def edits(W, u, ids, mode):
    check(mode in p.EDITS and abs(float(u.norm()) - 1) < 1e-9, "weight contrast")
    original = W[:, ids].double()
    direction = u @ original
    target = original if mode == "cut" else u[:, None] * direction
    pair = target.reshape(-1, 2, len(ids))
    quarter = torch.stack((pair[:, 1], -pair[:, 0]), 1).reshape_as(target)
    out = {}
    diffs = []
    for key, delta in zip(
        ("edit", *p.NULLS), (-target, quarter, -quarter), strict=True
    ):
        mat = W.detach().clone()
        mat[:, ids] = (original + delta).to(W.dtype)
        out[key] = mat
        diffs.append((mat[:, ids].double() - original).flatten())
    if mode == "cut":
        check(not out["edit"][:, ids].any(), "zeroed columns")
    z = torch.stack(diffs)
    return out, {
        "gram": (z @ z.T).tolist(),
        "ideal": float(target.norm()),
        "original": float(direction.norm()),
        "remaining": float((u @ out["edit"][:, ids].double()).norm()),
    }


def restore(W, mat, ids):
    restored = mat.clone()
    restored[:, ids] = W[:, ids]
    check(restored.equal(W), "weight undo")
    return restored


class Interventions:
    def __init__(self, expert, reader, selection):
        self.W = expert.down_proj.weight
        self.ids = selection
        self.matrices = {}
        self.stats = {}
        for k, idx in selection.items():
            for kind in p.EDITS:
                name = k + "." + kind
                self.matrices[name], self.stats[name] = edits(self.W, reader, idx, kind)

    def inputs(self, expert, host):
        x = host["feature"].repeat(64, 1)
        for operand, proj in (("act", expert.gate_proj), ("up", expert.up_proj)):

            def calc(mat, operand=operand):
                value = F.linear(x, mat)
                return (expert.act_fn(value) if operand == "act" else value)[
                    :64
                ].clone()

            W = proj.weight
            check(calc(W).equal(host[operand]), "input projection replay")
            other = host["up" if operand == "act" else "act"]
            for k, idx in self.ids.items():
                edited = W.detach().clone()
                edited[idx] = 0
                cut = self.matrices[k + ".cut"]["edit"]
                check(
                    project(calc(edited) * other, self.W).equal(
                        project(host["mid"], cut)
                    ),
                    "input row vs output column cut",
                )
                edited[idx] = W[idx]
                check(
                    edited.equal(W) and calc(edited).equal(host[operand]),
                    "input row undo",
                )

    def evaluate(self, start, end, z, bg, score):
        def hidden(mid, W=None):
            shared = project(mid, self.W if W is None else W)
            return z + palm.write(bg["routed"], shared, bg["gate"], bg["mlp_gain"])

        scores = {}
        controls = {}
        weights = {}

        def edge(name, x, y):
            turns, gram = palm.g.s.rotate(x, y)
            controls[name] = {"gram": gram, **{s: score(v) for s, v in turns.items()}}

        a, b = start["mid"], end["mid"]
        base = {"start": hidden(a), "end": hidden(b)}
        for name, h in base.items():
            scores[name] = score(h)
        edge("full", base["start"], base["end"])
        for k, idx in self.ids.items():
            mid = products(start, end, idx)
            states = base.copy()
            for name, v in mid.items():
                states[name] = hidden(v)
                scores[f"{k}.{name}"] = score(states[name])
            for name, (lo, hi) in p.EDGES.items():
                edge(f"{k}.{name}", states[lo], states[hi])
            for kind in p.EDITS:
                label = f"{k}.{kind}"
                for arm, W in self.matrices[label].items():
                    s, t = hidden(a, W), hidden(b, W)
                    weights[label + "." + arm] = {"start": score(s), "end": score(t)}
                    if arm == "edit":
                        if kind == "cut":
                            check(
                                s.equal(hidden(mid["only"], W))
                                and t.equal(hidden(mid["except"], W)),
                                "cut blocks subset",
                            )
                        original = restore(self.W, W, idx)
                        check(
                            hidden(a, original).equal(base["start"])
                            and hidden(b, original).equal(base["end"]),
                            "restored endpoints",
                        )
        return {"scores": scores, "controls": controls, "weights": weights}
