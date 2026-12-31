"""Causal transfer of a frozen role shift into the final residual and its complement."""

import json

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_alphashift as p
from experiments.cale import pivot_portage_gpu as prior
from experiments.cale.causal_stats import check

g = prior.g


def edits(x, tool, d):
    a = prior.changes(x, tool, d, 0)
    start = x[:, 59:61].double()
    bank = d[1].reshape(-1, 2)
    rot = torch.stack((-bank[:, 1], bank[:, 0]), -1).reshape_as(d[1])
    for key, v in (("minus60", -d[1]), ("orth60", rot)):
        z = start.clone()
        z[:, 1] += v
        a[key] = z.to(x.dtype)
    return a


def split(home, changed):
    # Two complementary edits. The recipient and donor only differ from 60 onward.
    tail = home.clone()
    tail[:, -1] = changed[:, -1]
    head = changed.clone()
    head[:, -1] = home[:, -1]
    check(
        torch.cat((head[:, :-1], tail[:, -1:]), 1).equal(changed)
        and torch.cat((tail[:, :-1], head[:, -1:]), 1).equal(home),
        "splice restore",
    )
    return tail, head


def advance(layer, args, i, x, y, paths, tool, d):
    if i == 34:
        moves = edits(x, tool, d)
        check(not paths and set(moves) == set(p.FIXED[1:]), "entry")
    else:
        paths[f"last{i}"], paths[f"prefix{i}"] = split(x[:, 59:].cpu(), paths["only60"])
    out = {}
    for k in p.ARMS[1 : len(p.FIXED) + 2 * (i - 34)]:
        z = x.clone()
        if i == 34:
            z[:, 59:61] = moves[k]
        else:
            z[:, 59:] = paths.pop(k).cuda()
        u = g.st.forward(layer, args, z)
        first = (
            63
            if k.startswith("last")
            else 60
            if k.startswith("prefix")
            or k in ("only60", "orth60", "minus60", "scaled60")
            else 59
        )
        check(u[:, :first].equal(y[:, :first]), "prefix invariant")
        if k == f"prefix{i}":
            check(
                u[:, 59:63].cpu().equal(out["only60"][:, :4]), "identical routed prefix"
            )
        out[k] = u[:, 59:].contiguous().cpu()
    check(not paths, "paths consumed")
    return out if i < 39 else {k: z[:, -1].contiguous() for k, z in out.items()}


def emit(lm, head, t, job):
    ids = torch.tensor(p.labels(job, t["n"]), device="cuda")
    fixed = torch.tensor([ord(c) - 33 for c in p.LETTERS], device="cuda")
    paths = t.pop("paths")
    scores = []
    for k in p.ARMS:
        h = t["states"]["clean"][:, -1].contiguous() if k == "native" else paths.pop(k)
        y = g.capture.old.raw(lm, head, h.cuda())
        if k == "native":
            digest = g.g.pre.digest(y)
        scores.append(torch.cat([g.capture.scores(y, ids), y[:, fixed].float()], 1))
    check(not paths, "all edits scored")
    t["out"] = {
        "ids": ids.tolist(),
        "nativeHash": digest,
        "scores": torch.stack(scores).tolist(),
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-757"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-alphashift-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-alphashift-tokens.json")[job]
    file = p.ROOT / "pivot-745" / p.bundle.NAME
    tool = p.bundle.Intervention(file)
    d = torch.from_numpy(p.bundle.decode(file.read_bytes()).copy()).cuda()
    anchor = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    counts = []
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == tokens, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n
        j = n % p.N
        check(n // p.N == i and (layer.ple is not None) == (i == 1), "layer order")
        n += 1
        if not j:
            layer.mlp.experts = g.grid.Fold(layer.mlp.experts.ex)
        t["n"] = j
        x = t["states"]["clean"].cuda()
        args, rb = t["b"]
        y = g.st.forward(layer, args, x)
        r = g.st.forward(layer, rb, t["roll"])
        check(y.roll(17, 0).equal(r), "permutation")
        t["states"]["clean"] = y.cpu()
        t["roll"] = r.cpu()
        del r
        if i >= 34:
            t["paths"] = advance(layer, args, i, x, y, t.get("paths", {}), tool, d)
        check(g.st.forward(layer, args, x).equal(y), "restored")
        if i == 39:
            emit(lm, head, t, job)
        if j == p.N - 1:
            ex = layer.mlp.experts
            check(
                ex.calls == p.CALLS[i] and ex.audits == ex.calls - 1 and ex.full == 1,
                "experts",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            print("completed", i, flush=True)

    report = g.port.compute(packed, source, job, step, prompts=inputs)
    check(
        n == 40 * p.N
        and report["tokens"] == tokens
        and all(report[k] == anchor[k] for k in ("source", "weights", "prior")),
        "checkpoint",
    )
    report.update(spec=p.spec(), undo_layers=40, fold=counts, artifact=p.bundle.SHA)
    full.atomic(path, json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
