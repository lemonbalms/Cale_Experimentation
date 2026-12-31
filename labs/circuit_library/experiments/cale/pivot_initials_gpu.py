"""Patch word versus all earlier broadcasts and transfer a direction across contexts."""

import json

import numpy as np
import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_initials as p
from experiments.cale import pivot_last_reads_gpu as g
from experiments.cale.causal_stats import check

st, port, grid, capture = g.st, g.port, g.grid, g.capture
LOC = p.SITES["late"]


def compress(z, start=0):
    # Only share a prefix when it is actually common, never after letter 1.
    a = z[:1, start:40]
    if start < 40:
        check(z[:, start:40].equal(a.expand(len(z), -1, -1)), "shared prefix")
    return (a.contiguous().cpu().clone(), z[:, max(start, 40) :].contiguous().cpu())


def expand(parts, x=None, start=0, device="cuda"):
    if isinstance(parts, torch.Tensor):
        return parts.to(device)
    a, b = parts
    h = torch.cat([a.to(device).expand(len(b), -1, -1), b.to(device)], 1)
    return torch.cat([x[:, :start], h], 1) if start else h


def split(x, y, direction):
    # Same joint displacement in the hidden state at 58 and 61.
    a = x[:, LOC].double()
    d = (y[:, LOC].double() - a).flatten(1)
    v = direction.flatten().double()
    norm = v.norm()
    check(torch.isfinite(norm) and norm > 0, "nonzero other-block mean")
    u = v / norm
    amp = (d * u).sum(-1, keepdim=True)
    move = amp * u
    turn = move.reshape(len(x), -1, 2)
    rot = torch.stack((-turn[..., 1], turn[..., 0]), -1).flatten(1)
    rest = d - move
    check(
        torch.allclose(move + rest, d, atol=1e-10, rtol=0)
        and torch.allclose(move.norm(dim=1), rot.norm(dim=1))
        and (rot * u).sum(1).abs().max() < 1e-8
        and (rest * u).sum(1).abs().max() < 1e-8,
        "projection",
    )
    diag = torch.stack([d.square().sum(1), amp[:, 0], rest.square().sum(1)], 1)
    data = {"axis": move, "rest": rest, "rotation": rot, "mean": v.expand_as(move)}
    return {k: (a + t.reshape_as(a)).to(x.dtype) for k, t in data.items()}, diag


def edit(x, y, k, parts):
    z = x.clone()
    sites = (31,) if k.startswith("word") else p.SITES.get(k, LOC)
    z[:, sites] = parts[k] if k in parts else y[:, sites]
    undo = z.clone()
    undo[:, sites] = x[:, sites]
    check(undo.equal(x), "exact reinsertion")
    if k.startswith("word"):
        check(torch.cat((y[:, :32], x[:, 32:]), 1).equal(z), "complement")
    return z


def startpos(k):
    return 31 if k.startswith("word") else min(p.SITES.get(k, LOC))


def score(lm, head, t, job, paths, y):
    ctx, n, _ = p.ROWS[t["n"]]
    ids = capture.labels({"b": t["b"], "n": n}, job, p.Panel(ctx))
    cols = torch.tensor([ord(c) - 33 for c in p.LETTERS], device=y.device)
    rows = []
    check(set(paths) == set(p.START), "all paths")
    for k in p.ARMS:
        last = y[:, -1].contiguous() if k == "native" else paths.pop(k).to(y.device)
        z = capture.old.raw(lm, head, last)
        if k == "native":
            digest = g.pre.digest(z)
        rows.append(
            torch.cat((capture.scores(z, ids), z.index_select(1, cols).float()), 1)
        )
    t["out"] = {
        "ids": ids.tolist(),
        "scores": torch.stack(rows).tolist(),
        "nativeHash": digest,
        "geometry": t.pop("geometry"),
    }


def pair(layer, lm, head, i, pair, job, direction=None):
    clean = [expand(t["states"]["clean"]) for t in pair]
    a, b = clean
    check(
        a[:, :31].equal(b[:, :31]) and (a[:, 31] != b[:, 31]).any(-1).all(),
        "token isolation",
    )
    if not i:
        check(a[:, 32:].equal(b[:, 32:]), "embedding")
    for side, t in enumerate(pair):
        x, other = clean[side], clean[1 - side]
        args, rb = t["b"]
        y = st.forward(layer, args, x)
        r = st.forward(layer, rb, expand(t["roll"]))
        check(y.roll(17, 0).equal(r), "permuted batch")
        t["roll"] = compress(r)
        t["states"]["clean"] = compress(y)
        del r
        parts = {}
        if i == 34:
            parts, geometry = split(x, other, direction if side == 0 else -direction)
            t["geometry"] = geometry.tolist()
        paths = t.setdefault("paths", {})
        for k, at in p.START.items():
            if i < at:
                continue
            start = startpos(k)
            z = edit(x, other, k, parts) if i == at else expand(paths.pop(k), x, start)
            v = st.forward(layer, args, z)
            check(v[:, :start].equal(y[:, :start]), "causal isolation")
            paths[k] = compress(v, start) if i < 39 else v[:, -1].contiguous().cpu()
            del v, z
        # After the only PLE layer the other prompt's layer arguments
        # have the same action on a restored residual.
        arg = pair[1 - side]["b"][0] if i >= 2 else args
        check(st.forward(layer, arg, x).equal(y), "restore and input symmetry")
        if i == 39:
            score(lm, head, t, job, paths, y)


def collect(ts):
    out = []
    for a, b in zip(ts[::2], ts[1::2], strict=True):
        u, v = [
            expand(t["states"]["clean"], device="cpu")[:, LOC].double() for t in (a, b)
        ]
        out.append((v - u).mean(0))
    return torch.stack(out)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    sidecar = dest / f"directions-{job}.npy"
    check(
        dest.name == "pivot-738"
        and not path.exists()
        and not sidecar.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-initials-inputs.json"),
        "frozen design",
    )
    before = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    tokens = preflight.read(p.ROOT / "pivot-initials-tokens.json")[job]

    def inputs(tok):
        a = p.encode(tok, job)
        check(lab_plan.digest(a) == tokens, "sealed prompts")
        return a

    ts, counts = [], []
    n = 0

    def step(layer, lm, head, i, t):
        nonlocal n
        row = n % len(p.ROWS)
        check(
            n // len(p.ROWS) == i and (layer.ple is not None) == (i == 1), "layer order"
        )
        n += 1
        t["n"] = row
        ts.append(t)
        if len(ts) != len(p.ROWS):
            return
        layer.mlp.experts = grid.Fold(layer.mlp.experts.ex)
        means = None
        if i == 34:
            means = collect(ts)
            check(
                means.shape == (32, 2, 8192) and torch.isfinite(means).all(),
                "directions",
            )
            with sidecar.open("xb") as f:
                np.save(f, means.numpy(), allow_pickle=False)
        for j in range(32):
            axis = means[j ^ 31].cuda() if i == 34 else None
            pair(layer, lm, head, i, ts[2 * j : 2 * j + 2], job, axis)
        ex = layer.mlp.experts
        check(
            ex.calls == p.CALLS[i] and ex.audits == ex.calls - 1 and ex.full == 1,
            "expert audit",
        )
        counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
        ts.clear()
        print("completed", i, flush=True)

    result = port.compute(packed, source, job, step, prompts=inputs)
    check(
        n == len(p.ROWS) * 40
        and not ts
        and result["tokens"] == tokens
        and all(result[k] == before[k] for k in ("source", "weights", "prior")),
        "checkpoint",
    )
    result.update(
        spec=p.spec(),
        undo_layers=40,
        fold=counts,
        directions=port.capture.file_hash(sidecar),
    )
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    run(**vars(port.cli.cli().parse_args()))
