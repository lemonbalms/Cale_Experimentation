"""Capture exact lexical changes, normalized projections, and common gain controls."""

import json

import torch
from torch.nn import functional as F

from experiments.cale import full, preflight
from experiments.cale import pivot_phrase as p
from experiments.cale import pivot_valve_gpu as v
from experiments.cale.causal_stats import check

m, g = v.m, v.g


def coordinates(raw, edits):
    x = raw[:, -1].double().reshape(len(raw), 4, 2048)
    weight = edits["native"].double()
    diff = weight[1] - weight[3]
    pair = diff.reshape(-1, 2)
    rot = torch.stack((-pair[:, 1], pair[:, 0]), 1).flatten()
    axis = torch.stack((diff, rot)).reshape(2, 4, 2048)
    block = (x[:, None] * axis).sum(-1) / 4
    logits = {k: F.linear(raw, edits[k])[:, -1].float() / 4 for k in p.prev.EDITS}
    # Audit the ideal unrounded rotation independently of BF16 parameter and matmul rounding.
    ref = (x.flatten(1) @ weight.T) / 4
    d, t = block.sum(-1).unbind(1)
    check(
        torch.allclose(d, ref[:, 1] - ref[:, 3], rtol=0, atol=1e-9),
        "projected difference",
    )
    exact = (x.flatten(1) @ (weight[1] - rot - weight[3] - rot)) / 4
    check(torch.allclose(exact, d - 2 * t, atol=1e-9, rtol=0), "control orientation")
    return {
        "block": block.tolist(),
        "logits": {k: q.tolist() for k, q in logits.items()},
    }


def corners(native):
    # Cast for the midpoint geometry only. Interventions use the two exact BF16 values.
    a, b = native[:, 1].double(), native[:, 3].double()
    origin = ((a + b) / 2)[:, None]
    rows = {
        k: native[:, idx]
        for k, idx in {
            "native": [0, 1, 2, 3],
            "swap": [0, 3, 2, 1],
            "both2": [0, 1, 2, 1],
            "both4": [0, 3, 2, 3],
        }.items()
    }
    offset = {k: y[:, [1, 3]].double() - origin for k, y in rows.items()}
    check(
        all(z.square().sum(1).equal((a - b).square() / 2) for z in offset.values()),
        "matched radii",
    )
    check((offset["native"] * offset["both2"]).sum(1).eq(0).all(), "orthogonal")
    check(rows["swap"][:, [0, 3, 2, 1]].equal(native), "restore gains")
    return rows


def readout(lm, head, path, params, t):
    gains = t.pop("gains")
    signals = t.pop("signals")
    rows = corners(gains["native"])
    check(rows["swap"].equal(gains["swap"]), "realized exchange")
    gains.update(rows)
    record = t.pop("record")
    for label, v0 in record["logits"].items():
        z = torch.tensor(v0, device=signals[0].device, dtype=torch.bfloat16)
        check(z.sigmoid().mul(2).equal(gains[label]), "exact sigmoid")
    record["gains"] = {k: gains[k].float().tolist() for k in (*p.EDITS, "equal")}
    record["arms"] = {}
    for pin in p.PINS:
        for mode in p.MODES:
            start = 0 if mode == "insert" else 15
            h, r, gate = m.parts(path.state(pin, start), params)
            scores = {}
            for label in p.EDITS:
                wrote, states = v.trajectory(path, pin, start, signals, gains[label])
                if label == "native":
                    check(
                        all(
                            wrote[j].equal(path.writes[pin, 0, (start & 1) ^ j])
                            and states[j].equal(path.state(pin, start ^ j))
                            for j in (0, 1)
                        ),
                        "path",
                    )
                for j, state in enumerate(states):
                    scores[f"{label}.{j}"] = m.b.score(lm, head, state)
                dx = (states[1].float() - states[0].float()).reshape_as(h)
                for source in (2, 4):
                    y = v.prior.c.transport(h, dx, source - 1, 3)
                    z = v.prior.c.apply_reader(y, r, gate, params[0])
                    scores[f"{label}.s{source}"] = m.score(head, z)
            check(
                m.score(head, m.blend(h, r, gate, params[0])) == scores["native.0"],
                "native reader",
            )
            for a, b, c in (("both2", "native", "swap"), ("both4", "swap", "native")):
                check(
                    scores[a + ".s2"] == scores[b + ".s2"]
                    and scores[a + ".s4"] == scores[c + ".s4"],
                    "source isolation",
                )
            record["arms"][f"{pin}.{mode}"] = scores
    return record


def collect(layer, lm, head, t, edits):
    captures = []

    def capture(_, args, out):
        if len(captures) == 1:
            t["record"] = coordinates(args[0], edits)
        captures.append(True)

    with layer.attn_hyper_connection.block_inject_weight.register_forward_hook(capture):
        v.hook38(layer, lm, head, t, edits)
    check(len(captures) == 4, "capture")


def prompts(tok, job, rows=None):
    batches = [p.encode(tok, words, frame) for words, frame in p.layout(job, rows)]
    changes = []
    for a, b in ((0, 4), (0, 2), (0, 1)):
        ids = [i for i in range(64) if batches[a][0][i] != batches[b][0][i]]
        check(len(ids) == 1, "single edit")
        changes.extend(ids)
    check(len(set(changes)) == 3 and changes[-1] == 23, "anchors")
    return batches, changes


def run(dest, packed, source, folder, job):
    path = dest / f"phrase-{job}.json"
    check(
        dest.name == "pivot-399"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-phrase-inputs.json") == p.spec()
        and g.port.capture.file_hash(p.ROOT / "pivot-valve.json") == p.PRIOR,
        "reference",
    )
    params = edits = stats = positions = None

    def encode(tok):
        nonlocal positions
        seq, positions = prompts(tok, job)
        return seq

    def step(layer, lm, head, i, t):
        nonlocal edits, params, stats
        if i == 38:
            weight = layer.attn_hyper_connection.block_inject_weight.weight
            if edits is None:
                check(
                    g.edit.digest(weight) == p.WEIGHT
                    and weight.shape == (4, 8192)
                    and weight.dtype == torch.bfloat16,
                    "parameter",
                )
                edits, stats = v.changes(weight)
            collect(layer, lm, head, t, edits)
            check(edits["native"].equal(weight), "unchanged")
            return
        if i == 39 and params is None:
            params = m.parameters(lm.hyper_connection_mixer)[0]
        m.b.step(layer, lm, head, i, t, read=lambda *a: readout(*a, params, t))

    out = g.port.compute(packed, source, job, step, prompts=encode)
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.WEIGHT,
        mixer=p.prev.prev.prev.prev.WEIGHTS,
        dose=stats,
        positions=positions,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
