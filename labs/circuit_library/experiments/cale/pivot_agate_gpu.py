"""Replay 421 and retain aggregate mixer inputs to the vocabulary projection."""

import json
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_agate as p
from experiments.cale import pivot_parallax_gpu as g
from experiments.cale.causal_stats import check

base = g.base


def core(x, u):
    peer = g.s.peer(x)
    step = ((peer.double() - x.double()) @ u)[:, None] * u
    return {p.NATIVE: x, p.FULL: peer, "core": (x.double() + step).to(x.dtype)}, {}


def sums(z, roles):
    check(
        z.shape == (64, 2048) and z.dtype == torch.bfloat16 and torch.isfinite(z).all(),
        "readout state",
    )
    left = torch.tensor(roles, device=z.device)
    return [z[mask].double().sum(0).tolist() for mask in (left, ~left)]


def run(dest, packed, source, folder, job):
    path = dest / f"agate-{job}.json"
    archive = p.ROOT / f"pivot-421/parallax-{job}.json"
    check(
        dest.name == "pivot-423"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-agate-inputs.json") == p.spec()
        and base.g.port.capture.file_hash(archive) == p.ARCHIVE[job],
        "source",
    )
    ref = preflight.read(archive)
    check(ref["spec"] == p.prev.spec(), "prior spec")
    d = torch.tensor(g.iris.r.data()["BD"], dtype=torch.float64)
    u = g.axis(d)
    counters = [[0, 0, 0] for _ in range(38)]

    def prompts(tok):
        seq = p.prev.encode(tok, job, p.prev.pairs())
        check(lab_plan.digest(seq) == ref["tokens"], "source tokens")
        return [seq[i] for i in p.INDICES]

    def build(x, ids, i):
        return core(x, u.to(x.device))

    progress = [0, 0]

    def step(layer, lm, head, i, t):
        if i < 38:
            base.fold.step(base.g, layer, lm, head, i, t, counters)
        elif i == 38:
            k = p.INDICES[progress[0]]
            progress[0] += 1
            base.verify(layer)
            base.cube.prepare(layer, t)
            g.spine.early(layer, t, k, p, build)
            del t["heads"], t["z"]
        else:
            k = p.INDICES[progress[1]]
            progress[1] += 1
            check(layer.ple is None, "39 inputs")
            states = g.iris.frozen(layer, lm, t)
            z = {
                key: lm.hyper_connection_mixer(x[:, None])[:, 0]
                for key, x in states.items()
            }
            native = []

            def capture(_, args):
                native.append(args[0][:, 0].clone())

            with head.register_forward_pre_hook(capture):
                g.spine.late_native(layer, lm, head, t)
            row = ref["rows"][k]
            check(
                len(native) == 5
                and native[0].equal(z[p.NATIVE])
                and native[-1].equal(native[0]),
                "readout order",
            )
            check(
                tuple(t["out"]["scores"]) == p.ARMS
                and all(
                    t["out"]["scores"][key] == row["scores"][key] for key in p.ARMS
                ),
                "archived replay",
            )
            check(
                g.iris.m.score(head, z["core"]) == row["held"]["core.7"]
                and g.iris.m.score(head, native[3]) == row["scores"]["core"],
                "clamped and live",
            )
            labels = p.roles(k, job)
            t["out"] = {
                "index": k,
                "clean": sums(native[0], labels),
                "held": sums(z["core"], labels),
                "live": sums(native[3], labels),
            }

    with (
        patch.object(g.spine.p, "SOURCES", ("core",)),
        patch.object(g.iris.p, "SOURCES", ("core",)),
        patch.object(base.fold, "Fold", g.PrefixFold),
    ):
        out = base.g.port.compute(packed, source, job, step, prompts=prompts)
    check(
        progress == [16, 16]
        and all(
            out[k] == ref[k]
            for k in ("source", "weights", "permutation_layers", "undo_layers", "job")
        ),
        "trunk",
    )
    out.update(spec=p.spec(), prior=p.ARCHIVE[job], fold=counters)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("matched", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
