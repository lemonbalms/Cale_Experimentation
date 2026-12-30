"""Calibration on the archived disjoint panel with direct input and output replays."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_birch as p
from experiments.cale import pivot_hazel_gpu as prior
from experiments.cale.causal_stats import check

s, g, w = prior.s, prior.g, prior.w


def last(x):
    return x.reshape(64, 64, -1)[:, -1].contiguous()


def read(h, x, st):
    wide = x.repeat(64, 1)
    gate = h.gate_proj(wide)[:64]
    up = h.up_proj(wide)[:64]
    check(
        gate.shape == up.shape == (64, 512)
        and h.act_fn(gate).equal(st["act"])
        and up.equal(st["up"]),
        "input replay",
    )
    return {
        "x": x.tolist(),
        "channel": torch.stack(
            [v[:, p.TARGET] for v in (gate, up, st["act"], st["mid"])], dim=1
        ).tolist(),
    }


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()
    hashes, groups = p.old.selection(p.ROOT)
    check(groups["T1"] == [p.TARGET], "frozen winner")

    def operate(layer, slots):
        check(s.verify(layer, source) == hashes, "checkpoint")
        h = layer.mlp.shared_expert
        for i, t in enumerate(slots):
            inputs = []

            def observe(_, args, inputs=inputs):
                inputs.append(last(args[0]))

            with h.register_forward_pre_hook(observe):
                states = s.capture(layer, t, i, vectors)
            check(
                len(inputs) == len(p.ARMS) + 1 and inputs[0].equal(inputs[-1]),
                "restored inputs",
            )
            bank = {k: {"15": t["tails"][k]} for k in p.SOURCES}
            if i in p.SCAN:
                a, b = states[p.NATIVE], states["core"]
                t["record"].update(
                    native=read(h, inputs[0], a),
                    changed=read(h, inputs[p.ARMS.index("core")], b),
                    weights=hashes,
                )
                for name, x, y in (("dropT1", b, a), ("keepT1", a, b)):
                    z = prior.replace(x["mid"], y["mid"], groups["T1"])
                    bank["core"][name] = s.inject(b, s.project(h.down_proj, z)).cpu()
            t["cross"] = bank
        check(s.verify(layer, source) == hashes, "checkpoint restoration")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", s.prev.late),
    ):
        g.base.execute(p, dest, packed, source, job, "birch", 440, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
