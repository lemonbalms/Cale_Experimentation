"""Parameter swaps on layer 38. Replay only terminal writes for controlled effects."""

import json
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from experiments.cale import full, preflight
from experiments.cale import pivot_polar_gpu as prior
from experiments.cale import pivot_valve as p
from experiments.cale.causal_stats import check

m, g = prior.m, prior.g


def changes(weight):
    w = weight.float()
    diff = w[3] - w[1]
    pair = diff.reshape(-1, 2)
    turn = torch.stack((pair[:, 1], -pair[:, 0]), dim=1).flatten()
    switched = weight[[0, 3, 2, 1]]
    half = w.clone()
    half[1] = half[3] = (w[1] + w[3]) / 2
    edits = {"native": weight.clone(), "swap": switched, "equal": half.to(weight.dtype)}
    for label, sign in (("plus", 1), ("minus", -1)):
        edit = w.clone()
        edit[1] += sign * turn
        edit[3] -= sign * turn
        edits[label] = edit.to(weight.dtype)
    stats = {}
    step = switched.double() - weight.double()
    size = step.norm()
    for k, x in edits.items():
        check(x[::2].equal(weight[::2]), "only rows 2 and 4")
        diff = x.double() - weight.double()
        if k == "native":
            continue
        ratio = (diff.norm() / size).item()
        cosine = ((step * diff).sum() / (size * diff.norm())).item()
        check(
            abs(ratio - (0.5 if k == "equal" else 1.0)) <= 0.01
            and abs(cosine - (1 if k in ("swap", "equal") else 0)) <= 0.01,
            "dose",
        )
        stats[k] = [ratio, cosine]
    check(switched[[0, 3, 2, 1]].equal(weight), "weight undo")
    return edits, stats


def hook38(layer, lm, head, t, edits):
    op = layer.attn_hyper_connection
    gains = []
    signals = []

    def observe(_, args, out):
        # b.step evaluates the rotated batch, native state, exchange, and undo in order.
        if len(gains) == 1:
            raw = args[0]
            check(raw.shape[0] == 64, "normalization input")
            computed = {
                k: (2 * torch.sigmoid(F.linear(raw, w) / 4))[:, -1].clone()
                for k, w in edits.items()
            }
            check(
                computed["native"].equal(out[:, -1].div(4).sigmoid().mul(2)),
                "native gain",
            )
            check(
                computed["swap"].equal(computed["native"][:, [0, 3, 2, 1]])
                and computed["equal"][:, 1].equal(computed["equal"][:, 3]),
                "gain swap",
            )
            restored = edits["swap"][[0, 3, 2, 1]]
            check(F.linear(raw, restored).equal(out), "restored projection")
            t["gains"] = computed
        gains.append(out[:, -1].clone())

    def emitted(_, args, out):
        v = out[0] if isinstance(out, tuple) else out
        signals.append(v[:, -1].clone())

    with ExitStack() as stack:
        stack.enter_context(op.block_inject_weight.register_forward_hook(observe))
        stack.enter_context(layer.linear_attn.register_forward_hook(emitted))
        m.b.step(layer, lm, head, 38, t)
    check(
        len(gains) == len(signals) == 4
        and gains[1].equal(gains[2])
        and gains[1].equal(gains[3])
        and signals[1].equal(signals[3]),
        "fixed injection",
    )
    t["signals"] = signals[1:3]


def trajectory(path, pin, start, signals, gains):
    operands = path.operands(pin, start)
    first = []
    final = []
    for i in (start & 1, 1 - (start & 1)):
        write = (signals[i][:, :, None] * gains[:, None, :]).transpose(1, 2).flatten(1)
        first.append(write)
        final.append(m.b.replay(path.start, [write, *operands[1:]]))
    return first, final


def readout(lm, head, path, params, t):
    results = {}
    gains = t.pop("gains")
    signals = t.pop("signals")
    for pin in p.PINS:
        for mode in p.MODES:
            start = 0 if mode == "insert" else 15
            h, r, gate = m.parts(path.state(pin, start), params)
            scores = {"base": m.score(head, m.blend(h, r, gate, params[0]))}
            stats = {}
            for label in p.EDITS:
                wrote, states = trajectory(path, pin, start, signals, gains[label])
                before = (wrote[1].float() - wrote[0].float()).reshape(len(h), 4, -1)
                dx = (states[1].float() - states[0].float()).reshape_as(h)
                stats[label] = {
                    "pre": prior.pair_stats(before[:, 1], before[:, 3]).tolist(),
                    "after": prior.pair_stats(dx[:, :, 1], dx[:, :, 3]).tolist(),
                }
                if label == "native":
                    check(
                        all(
                            wrote[j].equal(path.writes[pin, 0, (start & 1) ^ j])
                            and states[j].equal(path.state(pin, start ^ j))
                            for j in (0, 1)
                        ),
                        "original write and final state",
                    )
                if label == "equal":
                    check(before[:, 1].equal(before[:, 3]), "equal write")
                for j, state in enumerate(states):
                    scores[f"{label}.{j}"] = m.b.score(lm, head, state)
                for source in p.SOURCES:
                    for slot in p.READERS:
                        y = prior.c.transport(h, dx, source - 1, slot - 1)
                        z = prior.c.apply_reader(y, r, gate, params[0])
                        scores[f"{label}.{source}{slot}"] = m.score(head, z)
            check(scores["base"] == scores["native.0"], "native baseline")
            results[f"{pin}.{mode}"] = {"scores": scores, "stats": stats}
    return {"gains": {k: v.float().tolist() for k, v in gains.items()}, "arms": results}


def run(dest, packed, source, folder, job):
    path = dest / f"valve-{job}.json"
    parent = p.ROOT / "pivot-polar.json"
    check(
        dest.name == "pivot-398"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-valve-inputs.json") == p.spec()
        and g.port.capture.file_hash(parent) == p.PRIOR,
        "reference",
    )
    edits = params = stats = None

    def prompts(tok):
        encode = p.prev.prev.prev.prev.prev.prev.prev.encode
        return [encode(tok, words, frame) for words, frame in p.layout(job)]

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
                edits, stats = changes(weight)
            hook38(layer, lm, head, t, edits)
            check(edits["native"].equal(weight), "unaltered")
            return
        if i == 39 and params is None:
            params = m.parameters(lm.hyper_connection_mixer)[0]
        m.b.step(layer, lm, head, i, t, read=lambda *args: readout(*args, params, t))

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.WEIGHT,
        mixer=p.prev.prev.prev.WEIGHTS,
        dose=stats,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
