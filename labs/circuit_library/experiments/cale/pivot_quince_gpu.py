"""Intervene on the two uses of normalization in the actual final-token mixer."""

import torch

from experiments.cale import pivot_cocoa_gpu as old
from experiments.cale import pivot_quince as p
from experiments.cale.causal_stats import check

path, prior = old.path, old.prior
mix = path.mix


def corners(host, switched, matrix, idx):
    # Swap the input pair at the same token, never the attention result.
    z, dz = host["z"], switched["z"]
    w, dw = host["write"], switched["write"]
    start = host["mid"].clone()
    start[:, idx] = switched["mid"][:, idx]
    scalar = path.prev.mango.write(host, path.column.project(start, matrix))
    shared = path.prev.mango.write(host, switched["shared"])
    check(
        path.column.project(switched["mid"], matrix).equal(switched["shared"])
        and path.column.project(host["mid"], matrix).equal(host["shared"]),
        "original shared output",
    )
    cut = matrix.detach().clone()
    cut[:, idx] = 0
    check(
        path.column.project(start, cut).equal(path.column.project(host["mid"], cut)),
        "blocked product",
    )
    cut[:, idx] = matrix[:, idx]
    start[:, idx] = host["mid"][:, idx]
    restored = path.prev.mango.write(host, path.column.project(start, cut))
    check(restored.equal(z + w) and cut.equal(matrix), "column restoration")
    return {
        "scalar": scalar,
        "shared": shared,
        "write": z + dw,
        "skip": dz + w,
        "joint": dz + dw,
    }


def mix_grid(start, end, weights):
    # Hold the end value throughout. Remove the cross term independently
    # from the direct multiplier and from the RMS entering the sigmoid gate.
    x = start[0]
    y, r, g = end
    q, c, e = path.old.moments(x, y.double() - x.double())
    check(
        torch.allclose((q + c + e).rsqrt(), r.double(), atol=1e-9, rtol=2e-6),
        "full norm",
    )
    held = torch.where(c == 0, r, (q + e).rsqrt().float())
    check(path.prev.gate(y, r, weights).equal(g), "gate input")
    out = {"full": mix.blend(y, r, g, weights[0])}
    for group in p.GROUPS:
        mask = torch.tensor([str(i) in group for i in range(4)], device=y.device)
        mask = mask.view(1, 1, 4, 1)
        other = torch.where(mask, held, r)
        alt = path.prev.gate(y, other, weights)
        for name, s, t in (
            ("direct", other, g),
            ("gate", r, alt),
            ("both", other, alt),
        ):
            out[name + group] = mix.blend(y, s, t, weights[0])
        undo = torch.where(mask, r, other)
        check(
            undo.equal(r)
            and mix.blend(y, undo, path.prev.gate(y, undo, weights), weights[0]).equal(
                out["full"]
            ),
            "both branches restored",
        )
    check(tuple(out) == p.STATES, "readout grid")
    return out


def trace(a, b, weights, actual, raw, pack, initial, rotate):
    source = mix.parts(a, weights)
    base = mix.blend(*source, weights[0])
    check(base.equal(actual(a)), "starting mixer")
    turns, _ = rotate(a, b)
    targets = {"actual": b, **turns}
    steps = torch.stack([targets[k].double() - a.double() for k in p.VARIANTS], 1)
    branches = steps.unflatten(-1, (4, -1)).transpose(1, 2)
    scores = {"host": pack(initial), "source": pack(raw(base))}
    for variant, y in targets.items():
        grid = mix_grid(source, mix.parts(y, weights), weights)
        check(grid["full"].equal(actual(y)), "native mixer")
        same = (y == a).all(1)
        for state, h in grid.items():
            check(h[same].equal(base[same]), "unchanged example")
            logits = raw(h)
            if variant == "actual" and state == "full":
                check(logits.equal(initial), "full vocabulary restored")
            scores[variant + "." + state] = pack(logits)
    return {
        "scores": scores,
        "streams": (branches @ branches.transpose(-1, -2)).tolist(),
        "controls": {},
    }


class Experiment(old.Experiment):
    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        r, changed = refs
        mat = layer.mlp.shared_expert.down_proj.weight
        if not i:
            self.mix = mix.parameters(mixer)[0]
        sources = corners(r, changed, mat, p.COLUMNS[p.PANELS[i // 8][:2]])
        host = r["z"] + r["write"]

        def actual(x):
            return mixer(x[:, None])[:, 0]

        routes = {
            k: trace(a, host, self.mix, actual, raw, pack, initial, prior.g.s.rotate)
            for k, a in sources.items()
        }
        check(
            tuple(routes) == p.PATHS and logits(host).equal(initial), "path inventory"
        )
        if i == 31:
            check(
                all(
                    a.equal(b)
                    for a, b in zip(self.mix, mix.parameters(mixer)[0], strict=True)
                ),
                "mixer unchanged",
            )
        return {"routes": routes}


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="quince",
    )
