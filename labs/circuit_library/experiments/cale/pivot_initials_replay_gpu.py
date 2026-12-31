"""Evaluate a frozen 16,384-number intervention on pre-existing independent lists."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_initials_capsule as c
from experiments.cale import pivot_initials_gpu as g
from experiments.cale.causal_stats import check


def two_sum(a, b):
    """Keep the signed roundoff from an IEEE-754 addition (Knuth TwoSum)."""
    high = a + b
    b0 = high - a
    low = (a - (high - b0)) + (b - b0)
    return high, low


def modes(x, other, d, audit=None):
    a = x[:, g.LOC].double()
    delta, delta_low = two_sum(other[:, g.LOC].double(), -a)
    u = d.flatten() / d.norm()
    axis = ((delta.flatten(1) * u).sum(-1, keepdim=True) * u).reshape_as(a)
    rest, rest_low = two_sum(delta, -axis)
    pairs = d.reshape(-1, 2)
    turn = torch.stack((-pairs[:, 1], pairs[:, 0]), -1).reshape_as(d)
    check(
        abs((turn * d).sum().item()) < 1e-8 and torch.allclose(d.norm(), turn.norm()),
        "rotation",
    )
    simple = {
        "axis": axis,
        "rest": rest,
        "rotation": turn,
        "mean": d,
        "negative": -d,
    }
    projected = {k: (a + b).to(x.dtype) for k, b in simple.items()}
    # Test recombination before quantizing the standalone paths. No reference
    # values or fitted tolerances are used to replace mismatched coordinates.
    high, low = two_sum(axis, rest)
    step = high + (low + rest_low)
    check(step.equal(delta), "reconstitute displacement")
    base, base_low = two_sum(a, step)
    restored = base + (base_low + delta_low)
    projected["sum"] = restored.to(x.dtype)
    if audit is not None:
        naive = a + high
        lost = naive.to(x.dtype) != other[:, g.LOC]
        audit.update(
            different=int(lost.sum()),
            zero=int((lost & (other[:, g.LOC] == 0)).sum()),
            maximum=float((naive - restored).abs().max()),
        )
    check(restored.equal(other[:, g.LOC].double()), "exact FP64 reassembly")
    check(projected["sum"].equal(other[:, g.LOC]), "reconstitution")
    return projected


def emit(t, lm, head, job, anchor):
    i = t["n"] // 2
    part, n = c.layout(*c.HISTORY[i])
    ids = g.capture.labels({"b": t["b"], "n": n}, job, part)
    out = []
    last = t.pop("paths")
    native = t["states"]["clean"]
    cols = torch.tensor([ord(k) - 33 for k in "UCAD"], device="cuda")
    for k in c.ARMS:
        h = native[:, -1].contiguous() if k == "native" else last.pop(k)
        z = g.capture.old.raw(lm, head, h.cuda())
        if k == "native":
            digest = g.g.pre.digest(z)
        out.append(torch.cat([g.capture.scores(z, ids), z[:, cols].float()], 1))
    scores = torch.stack(out).tolist()
    check(
        not last
        and scores[c.ARMS.index("late")] == scores[-1]
        and ids.tolist() == anchor["ids"],
        "restoration",
    )
    if t["n"] % 2 == 0:
        check(
            digest == anchor["nativeHash"]
            and [r[:9] for r in scores[0]] == [r[:9] for r in anchor["scores"][0]],
            "original vocabulary",
        )
    t["out"] = {
        "nativeHash": digest,
        "scores": scores,
        "ids": ids.tolist(),
        "roundoff": t.pop("roundoff"),
    }


def run_pair(layer, i, pair, d):
    a, b = [t["states"]["clean"].cuda() for t in pair]
    check(
        a[:, :31].equal(b[:, :31]) and (a[:, 31] != b[:, 31]).any(-1).all(),
        "causal boundary",
    )
    if i == 0:
        check(a[:, 32:].equal(b[:, 32:]), "initial states")
    for x, other, t, alt, v in ((a, b, *pair, d), (b, a, *pair[::-1], -d)):
        args, rb = t["b"]
        y = g.st.forward(layer, args, x)
        r = g.st.forward(layer, rb, t["roll"])
        check(y.roll(17, 0).equal(r), "permutation")
        t["states"]["clean"] = y.cpu()
        t["roll"] = r.cpu()
        if i >= 34:
            parts = modes(x, other, v, t.setdefault("roundoff", {})) if i == 34 else {}
            paths = t.setdefault("paths", {})
            for k in c.EDITS:
                start = g.startpos(k)
                z = (
                    g.edit(x, other, k, parts)
                    if i == 34
                    else g.expand(paths.pop(k), x, start)
                )
                u = g.st.forward(layer, args, z)
                check(u[:, :start].equal(y[:, :start]), "scope")
                paths[k] = (
                    g.compress(u, start) if i < 39 else u[:, -1].contiguous().cpu()
                )
                del u, z
            check(
                all(
                    a.equal(b) for a, b in zip(paths["sum"], paths["late"], strict=True)
                )
                if i < 39
                else paths["sum"].equal(paths["late"]),
                "late equality",
            )
        check(g.st.forward(layer, alt["b"][0] if i >= 2 else args, x).equal(y), "undo")


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(dest.name == "pivot-743" and folder.is_dir() and not path.exists(), "fresh")
    vec, seals = c.load(c.ROOT)
    d = torch.from_numpy(vec).cuda()
    ref = preflight.read(c.ROOT / f"pivot-706/prefix-{job}.json")
    anchors = c.anchors(c.ROOT, job)
    n = 0
    batch = []
    counts = []

    def step(layer, lm, head, i, t):
        nonlocal n
        j = n % 32
        check(i == n // 32 and (layer.ple is not None) == (i == 1), "layer")
        if not j:
            layer.mlp.experts = g.grid.Fold(layer.mlp.experts.ex)
        n += 1
        t["n"] = j
        batch.append(t)
        if j % 2:
            run_pair(layer, i, batch, d)
            if i == 39:
                for t0 in batch:
                    emit(t0, lm, head, job, anchors[j // 2])
            batch.clear()
        if j == 31:
            ex = layer.mlp.experts
            check(
                ex.calls == 32 * (3 + int(i >= 34) * len(c.EDITS))
                and ex.full == 1
                and ex.audits == ex.calls - 1,
                "experts",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            print("completed", i, flush=True)

    result = g.port.compute(
        packed, source, job, step, prompts=lambda tok: c.encode(tok, job)
    )
    check(
        n == 40 * 32
        and not batch
        and all(result[k] == ref[k] for k in ("source", "weights", "prior")),
        "checkpoint",
    )
    result.update(
        spec=c.spec(), undo_layers=40, fold=counts, direction=seals["weights"]
    )
    full.atomic(path, json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
