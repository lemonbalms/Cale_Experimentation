"""Trace the real four-stream input mixer and replace one boundary at a time."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_palm_gpu as palm
from experiments.cale import pivot_plum as p
from experiments.cale import pivot_teak_edges as edges
from experiments.cale.causal_stats import check


def swap(x, mask):
    check(0 <= mask < 16, "stream mask")
    y = palm.peer(x)
    return torch.cat(
        [
            b if mask & bit else a
            for bit, a, b in zip(p.SINGLES, x.chunk(4, 1), y.chunk(4, 1), strict=True)
        ],
        1,
    )


def additive(rows, mask):
    host = rows[0].double()
    return host + sum(
        (rows[k].double() - host for k in p.SINGLES if mask & k), torch.zeros_like(host)
    )


def depart(values):
    records = []
    for i in range(1, 16):
        if i in p.SINGLES:
            continue
        target = additive(values, i)
        actual = values[i].double()
        rounded = target.to(values[0].dtype).double()
        records.append(
            torch.stack(
                [
                    (actual - values[0].double()).norm(dim=1),
                    (actual - target).norm(dim=1),
                    (rounded - target).norm(dim=1),
                ],
                -1,
            )
        )
    return torch.stack(records, 1).tolist()


def features(x, gate):
    return (gate * x).unflatten(-1, (4, -1)).mean(-2)


def operand(act, up):
    return torch.cat([act, up], -1)


def product(v):
    a, b = v.chunk(2, -1)
    return a * b


def grid(x, layer, hi):
    if hi:
        return F.linear(x, layer.weight.double())
    return layer(x.repeat(64, 1))[:64].clone()


class Route:
    def __init__(self, layer, mixer, ref, ids):
        self.mix = layer.mlp_hyper_connection
        self.expert = layer.mlp.shared_expert
        self.mixer = mixer
        self.ref = ref
        self.ids = ids

    def normal(self, x, hi):
        op = self.mix.hc_norm
        if not hi:
            return op(x)
        v = x.unflatten(-1, (4, -1))
        return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + op.eps)).flatten(
            1
        ) * (1 + op.weight.double())

    def trace(self, z, *, patch=None, hi=False):
        seen = {}
        patch = {} if patch is None else patch

        def step(k, v):
            x = patch.get(k, v)
            check(x.shape == v.shape and x.dtype == v.dtype, "boundary replacement")
            seen[k] = x
            return x

        z = step("input", z.double() if hi else z)
        norm = step("normal", self.normal(z, hi))
        low = step("low", grid(norm, self.mix.input_mix_weight_down, hi) / 4)
        silu = step("silu", F.silu(low))
        pre = step("pre", grid(silu, self.mix.input_mix_weight_up, hi))
        gate = step("gate", pre.sigmoid())
        x = step("feature", features(norm, gate))
        raw = grid(x, self.expert.gate_proj, hi)
        a = raw[:, self.ids]
        b = grid(x, self.expert.up_proj, hi)[:, self.ids]
        a, b = step("linear", operand(a, b)).chunk(2, -1)
        # Slicing before SiLU changes the elementwise kernel and can move
        # individual results by an ULP. Keep the full projection layout.
        raw[:, self.ids] = a
        activated = F.silu(raw) if hi else F.silu(raw.repeat(64, 1))[:64]
        ab = step("activated", operand(activated[:, self.ids], b))
        value = step("product", product(ab))
        check(set(patch) <= set(p.STAGES), "known boundary")
        if hi:
            return seen
        mid = self.ref["mid"].clone()
        mid[:, self.ids] = value
        projected = step("shared", edges.project(mid, self.expert.down_proj.weight))
        r = self.ref
        state = step(
            "state",
            r["z"] + palm.write(r["routed"], projected, r["gate"], r["mlp_gain"]),
        )
        step("mixed", self.mixer(state[:, None])[:, 0])
        return seen

    def run(self, refs):
        rows = [self.trace(v["z"]) for v in refs]
        for r, v in zip(refs, rows, strict=True):
            check(
                v["feature"].equal(r["feature"])
                and v["product"].equal(r["mid"][:, self.ids])
                and v["activated"].equal(
                    operand(r["act"][:, self.ids], r["up"][:, self.ids])
                ),
                "actual mixer operands",
            )
        check(
            rows[0]["shared"].equal(self.ref["shared"])
            and rows[0]["state"].equal(self.ref["z"] + self.ref["write"]),
            "host recovery",
        )
        high = [self.trace(v["z"], hi=True) for v in refs]
        geo = {}
        for key, points in (("actual", rows), ("fp64", high)):
            geo[key] = {k: depart([v[k] for v in points]) for k in points[0]}
        native, target = rows[0], rows[15]

        def fix(**patch):
            return self.trace(target["input"], patch=patch)

        a, b = native["activated"].chunk(2, 1)
        c, d = target["activated"].chunk(2, 1)
        extra = {
            "content": fix(gate=native["gate"]),
            "weights": fix(feature=features(native["normal"], target["gate"])),
            "act": fix(activated=operand(c, b)),
            "up": fix(activated=operand(a, d)),
        }
        check(
            fix(feature=native["feature"])["state"].equal(native["state"])
            and fix(product=native["product"])["state"].equal(native["state"]),
            "joint undo",
        )
        cuts = {}
        for k in p.CUTS:
            estimate = additive([r[k] for r in rows], 15).to(native[k].dtype)
            cuts[k] = fix(**{k: estimate})
        return rows, extra, cuts, geo
