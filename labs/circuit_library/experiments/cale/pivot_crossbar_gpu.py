"""Cross every raw stream displacement with every frozen reader in Qwen4."""

import json

from experiments.cale import full, preflight
from experiments.cale import pivot_crossbar as p
from experiments.cale import pivot_mixer_gpu as m
from experiments.cale.causal_stats import check

g = m.g


def transport(origin, delta, i, j):
    x = origin.float().clone()
    x[:, :, j] += delta[:, :, i]
    return x


def apply_reader(x, rms, gate, scale):
    # Keep transplanted additions in FP32 up to the normal model cast.
    n = m.transform(x, rms, scale).to(gate.dtype)
    return (n * gate).reshape_as(x).mean(2).squeeze(1)


def readout(lm, head, path, params):
    weights, edits, _ = params
    scale = weights[0]
    mixer = lm.hyper_connection_mixer
    data = {}
    for pin in p.PINS:
        for mode in p.MODES:
            start = 0 if mode == "insert" else 15
            states = [path.state(pin, k) for k in (start, start ^ 1)]
            a, d = [m.parts(h, weights) for h in states]
            h, r, gate = a
            delta = d[0].float() - h.float()
            norm = delta.double().norm(dim=-1).squeeze(1)
            z = {
                k: m.cross(a, d, scale, i)
                for k, i in (("base", 0), ("value", 1), ("joint", 7))
            }
            for i in range(4):
                keep = d[0].clone()
                keep[:, :, i] = h[:, :, i]
                z[f"omit{i}"] = m.blend(keep, r, gate, scale)
                for j in range(4):
                    x = transport(h, delta, i, j)
                    z[f"{i}{j}"] = apply_reader(x, r, gate, scale)
                single = h.clone()
                single[:, :, i] = d[0][:, :, i]
                check(z[f"{i}{i}"].equal(m.blend(single, r, gate, scale)), "diagonal")
            u = p.TARGET
            key = f"{u}{u}"
            raw = transport(h, delta, u, u)
            controls, geometry = m.perp.perpendicular(z["base"], z[key])
            z["plus"], z["minus"] = controls[:, 0], controls[:, 1]
            for label, up in edits.items():
                end = weights[2].clone().reshape(4, 2048, -1)
                end[u] = up
                x, y, mod = m.parts(states[0], (*weights[:2], end.flatten(0, 1)))
                check(
                    x.equal(h)
                    and y.equal(r)
                    and mod[:, :, : u * 2048].equal(gate[:, :, : u * 2048]),
                    "off-target edits",
                )
                if label == "zero":
                    check((mod[:, :, u * 2048 :] == 0.5).all(), "constant quarter")
                z[label + "0"] = m.blend(h, r, mod, scale)
                z[label + "1"] = apply_reader(raw, r, mod, scale)
            scores = {k: m.score(head, v) for k, v in z.items()}
            for k, h0 in zip(("base", "joint"), states, strict=True):
                check(
                    z[k].equal(mixer(h0[:, None]).squeeze(1))
                    and scores[k] == m.b.score(lm, head, h0),
                    "full replay",
                )
            restored = tuple(dict(mixer.named_parameters())[k] for k in p.prev.WEIGHTS)
            check(
                all(x.equal(y) for x, y in zip(weights, restored, strict=True)),
                "weights",
            )
            _, r0, g0 = m.parts(states[0], restored)
            check(
                m.score(head, apply_reader(raw, r0, g0, restored[0])) == scores[key],
                "restoration",
            )
            data[f"{pin}.{mode}"] = {
                "scores": scores,
                "length": norm.tolist(),
                "geometry": geometry.tolist(),
            }
    return data


def run(dest, packed, source, folder, job):
    path = dest / f"crossbar-{job}.json"
    parent = p.ROOT / "pivot-mixer.json"
    ref = preflight.read(parent)
    check(
        dest.name == "pivot-396"
        and not path.exists()
        and p.TARGET == 3
        and preflight.read(p.ROOT / "pivot-crossbar-inputs.json") == p.spec()
        and g.port.capture.file_hash(parent) == p.PRIOR
        and ref["verdict"]["path"]
        and ref["verdict"]["weight"],
        "reference",
    )
    params = None

    def prompts(tok):
        encode = p.prev.prev.prev.prev.prev.encode
        return [encode(tok, words, frame) for words, frame in p.layout(job)]

    def step(layer, lm, head, i, t):
        nonlocal params
        if i == 39 and params is None:
            weights, _, _ = m.parameters(lm.hyper_connection_mixer)
            up = weights[-1].reshape(4, 2048, -1)[p.TARGET]
            base = up.double()
            edits = m.modifications(up)
            stats = {}
            for k, w in edits.items():
                delta = w.double() - base
                ratio = (delta.norm() / base.norm()).item()
                cos = ((delta * base).sum() / (base.norm() * delta.norm())).item()
                check(
                    abs(ratio - 1) <= 0.01
                    and abs(cos - {"zero": -1, "double": 1}.get(k, 0)) <= 0.01,
                    "geometry",
                )
                stats[k] = [ratio, cos]
            params = weights, edits, stats
        m.b.step(layer, lm, head, i, t, read=lambda *args: readout(*args, params))

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    out.update(spec=p.spec(), prior=p.PRIOR, mixer=p.prev.WEIGHTS, edits=params[-1])
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
