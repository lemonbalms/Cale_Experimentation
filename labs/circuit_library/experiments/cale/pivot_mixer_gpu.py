"""Cross value, RMS and gate in a detached copy of the native BF16 readout."""

import json

import torch
from torch.nn import functional as F

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_bypass_gpu as b
from experiments.cale import pivot_mixer as p
from experiments.cale import pivot_perp_gpu as perp
from experiments.cale.causal_stats import check

g = b.g


def transform(value, rms, scale):
    return ((value.float() * rms).flatten(-2) * (1.0 + scale.float())).to(value.dtype)


def parts(h, weights):
    scale, down, up = weights
    value = h.reshape(len(h), 1, 4, -1)
    rms = torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-6)
    u = transform(value, rms, scale)
    gate = F.linear(F.silu(F.linear(u, down) / 4), up).sigmoid()
    return value, rms, gate


def blend(value, rms, gate, scale):
    h = transform(value, rms, scale)
    return (h * gate).reshape_as(value).mean(dim=2).squeeze(1)


def cross(origin, target, scale, mask):
    return blend(
        *(target[i] if mask & k else origin[i] for i, k in enumerate(p.VARIABLE)), scale
    )


def modifications(up):
    # Rotate each pair of adjacent columns without using any input or answer.
    pair = up.reshape(-1, 2)
    delta = torch.stack((pair[:, 1], -pair[:, 0]), dim=1).reshape_as(up)
    return {
        "zero": torch.zeros_like(up),
        "double": up * 2,
        "left": up + delta,
        "right": up - delta,
    }


def parameters(m):
    check(m.hc_norm.eps == 1e-6 and m.hc_count == 4 and m.hidden_size == 2048, "shape")
    items = dict(m.named_parameters())
    check(
        {k: g.edit.digest(v) for k, v in items.items()} == p.WEIGHTS, "mixer identity"
    )
    weights = tuple(items[k].clone() for k in p.WEIGHTS)
    up = weights[-1]
    baseline = up.double()
    length = baseline.norm()
    edits = modifications(up)
    stats = {}
    for name, w in edits.items():
        step = w.double() - baseline
        ratio = (step.norm() / length).item()
        cosine = ((step * baseline).sum() / (length * step.norm())).item()
        expected = {"zero": -1, "double": 1}.get(name, 0)
        check(
            abs(ratio - 1) <= 0.01 and abs(cosine - expected) <= 0.01,
            "parameter geometry",
        )
        stats[name] = [ratio, cosine]
    return weights, edits, stats


def score(head, z):
    y = head(z[:, None]).squeeze(1).float()
    check(y.shape[1] > 100000 and torch.isfinite(y).all(), "vocabulary")
    v, k = y.topk(2)
    return {
        "letters": y[:, 32:58].cpu().tolist(),
        "top": k.cpu().tolist(),
        "values": v.cpu().tolist(),
    }


def readout(lm, head, path, params):
    m = lm.hyper_connection_mixer
    weights, edits, _ = params
    scale = weights[0]
    data = {}
    for pin in p.PINS:
        for mode in p.MODES:
            start = 0 if mode == "insert" else 15
            states = [path.state(pin, k) for k in (start, start ^ 1)]
            a, d = [parts(x, weights) for x in states]
            z = {str(k): cross(a, d, scale, k) for k in range(8)}
            for k, x in zip(("0", "7"), states, strict=True):
                check(z[k].equal(m(x[:, None]).squeeze(1)), "native mixer")
            for j in range(4):
                for prefix, left, right in (("only", a, d), ("omit", d, a)):
                    h = left[0].clone()
                    h[:, :, j] = right[0][:, :, j]
                    z[prefix + str(j)] = blend(h, a[1], a[2], scale)
            geometry = {}
            for k in ("1", "7"):
                controls, geo = perp.perpendicular(z["0"], z[k])
                geometry[k] = geo.tolist()
                z[k + "+"] = controls[:, 0]
                z[k + "-"] = controls[:, 1]
            for label, w in edits.items():
                new = (*weights[:2], w)
                x, y = [parts(h, new) for h in states]
                if label == "zero":
                    check((x[2] == 0.5).all() and (y[2] == 0.5).all(), "constant gate")
                for k in (0, 1, 7):
                    z[label + str(k)] = cross(x, y, scale, k)
            scores = {name: score(head, v) for name, v in z.items()}
            original = tuple(dict(m.named_parameters())[k] for k in p.WEIGHTS)
            check(
                all(x.equal(y) for x, y in zip(original, weights, strict=True)),
                "no mutation",
            )
            x, y = [parts(h, original) for h in states]
            for k in (0, 1, 7):
                restored = cross(x, y, original[0], k)
                check(
                    restored.equal(z[str(k)])
                    and score(head, restored) == scores[str(k)],
                    "undo",
                )
            check(
                all(
                    b.score(lm, head, h) == scores[k]
                    for h, k in zip(states, ("0", "7"), strict=True)
                ),
                "native scores",
            )
            data[f"{pin}.{mode}"] = {"geometry": geometry, "scores": scores}
    return data


def run(dest, packed, source, folder, job):
    path = dest / f"mixer-{job}.json"
    parent = p.ROOT / "pivot-detour.json"
    link = p.ROOT / f"pivot-394/detour-{job}.json"
    prior = preflight.read(link)
    ref = preflight.read(parent)
    check(
        dest.name == "pivot-395"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-mixer-inputs.json") == p.spec()
        and g.port.capture.file_hash(parent) == p.PRIOR
        and ref["verdict"]["site"]["path"]
        and ref["verdict"]["site"]["rank"]
        and ref["hashes"][f"pivot-394/detour-{job}.json"]
        == g.port.capture.file_hash(link),
        "protocol",
    )
    params = None
    tokens = {}

    def prompts(tok):
        batches = []
        for label, group in zip(
            p.COHORTS, (p.prev.layout(job), p.layout(job)), strict=True
        ):
            seq = [
                p.prev.prev.prev.prev.encode(tok, words, frame)
                for words, frame in group
            ]
            tokens[label] = lab_plan.digest(seq)
            batches += seq
        check(
            tokens["replay"] == prior["tokens"] and tokens["fresh"] != tokens["replay"],
            "tokens",
        )
        return batches

    def step(layer, lm, head, i, t):
        nonlocal params
        if i == 39 and params is None:
            params = parameters(lm.hyper_connection_mixer)
        b.step(layer, lm, head, i, t, read=lambda *args: readout(*args, params))

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    check(
        all(
            out[k] == prior[k]
            for k in ("job", "weights", "source", "permutation_layers", "undo_layers")
        ),
        "trunk",
    )
    for row, old in zip(out["rows"][:8], prior["rows"], strict=True):
        for k, v in row.items():
            pin, mode = k.split(".")
            parent_scores = old["arms"]["head"][pin]["scores"]
            check(
                v["scores"]["0"]
                == parent_scores["clean" if mode == "insert" else "changed"]
                and v["scores"]["7"] == parent_scores[mode + ".0"],
                "direct replay",
            )
    out.update(
        spec=p.spec(), prior=p.PRIOR, cohorts=tokens, mixer=p.WEIGHTS, edits=params[-1]
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
