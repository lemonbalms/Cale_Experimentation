"""Replay the two archived direction donors and a fresh full position factorial."""

import json

import numpy as np
import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_initials_gpu as g
from experiments.cale import pivot_relays as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_initials_replay_gpu import two_sum


def modes(x, y, d):
    """Mean and its controls can be computed from x alone. Only the split needs y."""
    a = x[:, p.PAIR].double()
    u = d / d.norm()
    blocks = d.reshape(-1, 2)
    turn = torch.stack((-blocks[:, 1], blocks[:, 0]), -1).reshape_as(d)
    check(
        torch.allclose(turn.norm(), d.norm()) and (turn * d).sum().abs() < 1e-8,
        "rotation",
    )
    standalone = {"mean": d, "negative": -d, "rotation": turn, "swap": d.flip(0)}
    out = {k: (a + v).to(x.dtype) for k, v in standalone.items()}
    delta, low = two_sum(y[:, p.PAIR].double(), -a)
    amp = (delta * u).sum((1, 2))
    axis = amp[:, None, None] * u
    rest, err = two_sum(delta, -axis)
    out.update(axis=(a + axis).to(x.dtype), rest=(a + rest).to(x.dtype))
    hi, lo = two_sum(axis, rest)
    step = hi + (lo + err)
    check(step.equal(delta), "exact displacement")
    h, l = two_sum(a, step)
    restored = h + (l + low)
    check(restored.equal(y[:, p.PAIR].double()), "exact reconstruction")
    out["sum"] = restored.to(x.dtype)
    diag = torch.stack([delta.square().sum((1, 2)), amp, rest.square().sum((1, 2))], 1)
    return out, diag


def edit(x, y, k, fixed):
    sites = p.SITES.get(k, p.PAIR)
    z = x.clone()
    z[:, sites] = fixed[k] if k in fixed else y[:, sites]
    undo = z.clone()
    undo[:, sites] = x[:, sites]
    check(undo.equal(x), "reinsert")
    return z


def evolve(layer, i, pair, donors, training):
    a, b = [g.expand(t["states"]["clean"]) for t in pair]
    check(
        a[:, :31].equal(b[:, :31]) and (a[:, 31] != b[:, 31]).any(-1).all(),
        "causal prefix",
    )
    if not i:
        check(a[:, 32:].equal(b[:, 32:]), "embeddings")
    if i == 34 and training:
        # Both frozen sources are computed before the first recipient is visited.
        d = (b[:, p.PAIR].double() - a[:, p.PAIR].double()).mean(0)
        check(d.shape == (2, 8192) and torch.isfinite(d).all() and d.norm() > 0, "mean")
        donors.append(d)
    for side, (x, other, t, alt) in enumerate(((a, b, *pair), (b, a, *pair[::-1]))):
        args, rb = t["b"]
        y = g.st.forward(layer, args, x)
        r = g.st.forward(layer, rb, g.expand(t["roll"]))
        check(y.roll(17, 0).equal(r), "permutation")
        t["roll"] = g.compress(r)
        t["states"]["clean"] = g.compress(y)
        del r
        if i >= 34 and not training:
            fixed = {}
            if i == 34:
                t["geometry"] = []
                for key, d in zip(("far", "same"), donors, strict=True):
                    parts, diag = modes(x, other, -d if side else d)
                    fixed.update({key + "." + k: v for k, v in parts.items()})
                    t["geometry"].append(diag.tolist())
                check(set(fixed) == set(p.FIXED), "fixed edits")
            paths = t.setdefault("paths", {})
            for k in p.ARMS[1:]:
                start = min(p.SITES.get(k, p.PAIR))
                z = (
                    edit(x, other, k, fixed)
                    if i == 34
                    else torch.cat([x[:, :start], paths.pop(k).cuda()], 1)
                )
                v = g.st.forward(layer, args, z)
                check(v[:, :start].equal(y[:, :start]), "scope")
                paths[k] = (v[:, start:] if i < 39 else v[:, -1]).contiguous().cpu()
                del z, v
            check(
                paths["m3"].equal(paths["far.sum"])
                and paths["m3"].equal(paths["same.sum"]),
                "joint restoration",
            )
        check(
            g.st.forward(layer, alt["b"][0] if i >= 2 else args, x).equal(y),
            "input symmetry",
        )


def emit(t, lm, head, j, archive):
    row = t["n"]
    y = g.expand(t["states"]["clean"])
    if row < len(p.SOURCE):
        z = g.capture.old.raw(lm, head, y[:, -1].contiguous())
        digest = g.g.pre.digest(z)
        check(digest == archive[p.SOURCE[row]]["nativeHash"], "exact donor vocabulary")
        t["out"] = {"nativeHash": digest}
        return
    ctx, n, _ = p.ROWS[row - len(p.SOURCE)]
    ids = g.capture.labels({"b": t["b"], "n": n}, j, p.Panel(ctx))
    paths = t.pop("paths")
    cols = torch.tensor([ord(k) - 33 for k in p.LETTERS], device="cuda")
    scores = []
    for k in p.ARMS:
        h = y[:, -1].contiguous() if k == "native" else paths.pop(k).cuda()
        z = g.capture.old.raw(lm, head, h)
        if k == "native":
            digest = g.g.pre.digest(z)
        scores.append(torch.cat([g.capture.scores(z, ids), z[:, cols].float()], 1))
    check(not paths, "path order")
    t["out"] = {
        "nativeHash": digest,
        "scores": torch.stack(scores).tolist(),
        "ids": ids.tolist(),
        "geometry": t.pop("geometry"),
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    sidecar = dest / f"directions-{job}.npy"
    check(
        dest.name == "pivot-745"
        and folder.is_dir()
        and not path.exists()
        and not sidecar.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-relays-inputs.json"),
        "sealed plan",
    )
    tokens = preflight.read(p.ROOT / "pivot-relays-tokens.json")[job]
    archive = preflight.read(p.ROOT / "pivot-738/chain-0.json")
    check(archive["job"] == 0 and archive["spec"] == p.prev.spec(), "donors")

    def inputs(tok):
        a = p.encode(tok, job)
        check(lab_plan.digest(a) == tokens, "frozen tokens")
        return a

    count = 0
    donors, batch, counts = [], [], []

    def step(layer, lm, head, i, t):
        nonlocal count
        j = count % p.N
        check(i == count // p.N and (layer.ple is not None) == (i == 1), "layer")
        if not j:
            layer.mlp.experts = g.grid.Fold(layer.mlp.experts.ex)
        count += 1
        t["n"] = j
        batch.append(t)
        if j % 2:
            evolve(layer, i, batch, donors, j < len(p.SOURCE))
            if i == 39:
                for item in batch:
                    emit(item, lm, head, job, archive["rows"])
            batch.clear()
        if j == p.N - 1:
            if i == 34:
                with sidecar.open("xb") as f:
                    np.save(f, torch.stack(donors).cpu().numpy(), allow_pickle=False)
            ex = layer.mlp.experts
            check(
                ex.calls == p.CALLS[i] and ex.full == 1 and ex.audits == ex.calls - 1,
                "audited experts",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            print("completed", i, flush=True)

    r = g.port.compute(packed, source, job, step, prompts=inputs)
    check(
        count == 40 * p.N
        and not batch
        and r["tokens"] == tokens
        and all(r[k] == archive[k] for k in ("source", "weights", "prior")),
        "model",
    )
    r.update(
        spec=p.spec(),
        fold=counts,
        undo_layers=40,
        directions=g.port.capture.file_hash(sidecar),
    )
    full.atomic(path, json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
