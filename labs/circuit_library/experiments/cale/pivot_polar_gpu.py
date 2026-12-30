"""Cross realized displacement lengths before the final grouped RMS cast."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_crossbar_gpu as c
from experiments.cale import pivot_polar as p
from experiments.cale.causal_stats import check

m = c.m
g = m.g


def pair_stats(u, v):
    a, b = u.double(), v.double()
    s = a.norm(dim=-1)
    t = b.norm(dim=-1)
    cosine = (a * b).sum(-1) / (s * t).clamp_min(1.0e-100)
    return torch.stack((s, t, cosine), dim=-1).reshape(len(a), 3)


def move(h, host, vector, reference):
    a = vector.double()
    length = a.norm(dim=-1, keepdim=True)
    target = reference.double().norm(dim=-1, keepdim=True)
    shift = a * (target / length.clamp_min(1.0e-100))
    y = h.float().clone()
    y[:, :, host] += shift.float()
    realized = y[:, :, host].double() - h[:, :, host].double()
    return y, pair_stats(realized, vector)


def combine(r, scale, gate, host, mask):
    """The host picks the baseline vector. All other slots stay untouched."""
    result = []
    for j, ref in enumerate((r, scale, gate)):
        group = ref.clone().reshape(1 if j == 1 else len(r), 4, -1)
        group[:, host] = ref.reshape_as(group)[:, 3 if mask & (1 << j) else 0]
        result.append(group.reshape_as(ref))
    return result


def probes(a, d, scale, prior):
    h, r, gate = a
    delta = d[0].float() - h.float()
    vec = {i: delta[:, :, i - 1] for i in p.SOURCES}
    stats = {
        "before": pair_stats(prior[:, 1], prior[:, 3]).tolist(),
        "after": pair_stats(vec[2], vec[4]).tolist(),
    }
    z = {"base": m.cross(a, d, scale, 0), "joint": m.cross(a, d, scale, 7)}
    geo = {}
    for slot in p.READERS:
        host = slot - 1
        arms = {}
        for direction in p.SOURCES:
            for length in p.SOURCES:
                k = f"{slot}.{direction}{length}"
                y, info = move(h, host, vec[direction], vec[length])
                if direction == length:
                    check(
                        y.equal(c.transport(h, delta, direction - 1, host)),
                        "native shift",
                    )
                    arms[direction] = y
                else:
                    stats[k] = info.tolist()
                z[k] = c.apply_reader(y, r, gate, scale)
                if slot == 4 and direction != length:
                    controls, geometry = m.perp.perpendicular(z["base"], z[k])
                    z[k + "+"], z[k + "-"] = controls[:, 0], controls[:, 1]
                    geo[k] = geometry.tolist()
        for mask in range(8):
            rms, w, alpha = combine(r, scale, gate, host, mask)
            values = {0: h, **arms}
            for source, x in values.items():
                out = c.apply_reader(x, rms, alpha, w)
                if mask == (7 if host else 0):
                    key = f"{slot}.{source}{source}" if source else "base"
                    check(z[key].equal(out), "native factor baseline")
                else:
                    z[f"{slot}.{mask}.{source}"] = out
        rms, w, alpha = combine(r, scale, gate, host, 7 if host else 0)
        check(
            rms.equal(r)
            and w.equal(scale)
            and alpha.equal(gate)
            and c.apply_reader(h, rms, alpha, w).equal(z["base"]),
            "factor restoration",
        )
    check(
        z["4.44"].equal(
            m.blend(torch.cat((h[:, :, :3], d[0][:, :, 3:]), 2), r, gate, scale)
        ),
        "direct stream",
    )
    return z, stats, geo


def readout(lm, head, path, weights):
    data = {}
    for pin in p.PINS:
        for mode in p.MODES:
            start = 0 if mode == "insert" else 15
            states = [path.state(pin, k) for k in (start, start ^ 1)]
            a, d = [m.parts(h, weights) for h in states]
            prior = (
                path.writes[pin, 0, 1].float() - path.writes[pin, 0, 0].float()
            ).reshape(len(states[0]), 4, -1)
            z, stats, geo = probes(a, d, weights[0], prior)
            scores = {k: m.score(head, v) for k, v in z.items()}
            for k, h0 in zip(("base", "joint"), states, strict=True):
                check(
                    z[k].equal(lm.hyper_connection_mixer(h0[:, None]).squeeze(1))
                    and scores[k] == m.b.score(lm, head, h0),
                    "native scores",
                )
            original = tuple(
                dict(lm.hyper_connection_mixer.named_parameters())[k]
                for k in p.prev.prev.WEIGHTS
            )
            check(
                all(x.equal(y) for x, y in zip(weights, original, strict=True)),
                "original weights",
            )
            data[f"{pin}.{mode}"] = {"scores": scores, "stats": stats, "geometry": geo}
    return data


def run(dest, packed, source, folder, job):
    path = dest / f"polar-{job}.json"
    parent = p.ROOT / "pivot-crossbar.json"
    ref = preflight.read(parent)
    check(
        dest.name == "pivot-397"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-polar-inputs.json") == p.spec()
        and g.port.capture.file_hash(parent) == p.PRIOR
        and ref["verdict"]["path"]
        and ref["verdict"]["weight"],
        "reference",
    )
    params = None

    def prompts(tok):
        encode = p.prev.prev.prev.prev.prev.prev.encode
        return [encode(tok, words, frame) for words, frame in p.layout(job)]

    def step(layer, lm, head, i, t):
        nonlocal params
        if i == 39 and params is None:
            params = m.parameters(lm.hyper_connection_mixer)[0]
        m.b.step(layer, lm, head, i, t, read=lambda *args: readout(*args, params))

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    out.update(spec=p.spec(), prior=p.PRIOR, mixer=p.prev.prev.WEIGHTS)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
