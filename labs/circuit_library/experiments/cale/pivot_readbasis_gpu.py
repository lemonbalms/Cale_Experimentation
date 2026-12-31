"""Replay a held-out mean vector in the last two-head projection input."""

import json
from hashlib import sha256

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_lettergate_gpu as ref
from experiments.cale import pivot_readbasis as p
from experiments.cale import pivot_readpair_gpu as prev
from experiments.cale.causal_stats import check

g = ref.g


def archive(x, path):
    check(x.shape == (64, 32, 128), "anchor layout")
    mean = x.double().mean(0).float().contiguous().cpu()
    check(
        torch.isfinite(mean).all() and (mean.reshape(16, -1).norm(dim=1) > 0).all(),
        "pair means",
    )
    raw = mean.numpy().tobytes()
    with path.open("xb") as f:
        f.write(raw)
    data = path.read_bytes()
    restored = (
        torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(32, 128).clone()
    )
    check(len(data) == 16384 and data == raw and restored.equal(mean), "disk replay")
    return restored.to(x.device), {
        "bytes": len(data),
        "sha": sha256(data).hexdigest(),
        "slice": sha256(data[1024:2048]).hexdigest(),
    }


def components(d, mean):
    check(d.ndim == 3 and d.shape[1:] == mean.shape == (2, 128), "components")
    m = mean.double()
    f = d.double()
    z = m.reshape(-1, 2)
    rot = torch.stack((-z[:, 1], z[:, 0]), dim=1).reshape_as(m)
    check(
        (rot * m).sum().abs() < 1e-9
        and torch.equal(rot.reshape(-1, 2).square().sum(1), z.square().sum(1)),
        "length and orthogonality",
    )
    scale = (f * m).sum((1, 2)) / m.square().sum()
    par = scale[:, None, None] * m
    perp = f - par
    check(
        torch.allclose(par + perp, f, atol=1e-9, rtol=0)
        and ((perp * m).sum((1, 2)).abs() < 1e-8).all(),
        "decomposition",
    )
    record = torch.stack(
        [
            f.square().sum((1, 2)),
            par.square().sum((1, 2)),
            perp.square().sum((1, 2)),
            (f - m).square().sum((1, 2)),
            scale,
        ],
        1,
    )
    return par, perp, rot, record


def update(x, delta, k="p2"):
    a, b = p.prior.PAIRS[k]
    out = x.clone()
    out[:, a:b] = (x[:, a:b].double() + delta.double()).to(x.dtype)
    return out


def interventions(u, v, mean, info):
    for k, (a, b) in p.prior.PAIRS.items():
        yield f"only.{k}.1", prev.splice(u, v, k)
        yield f"rest.{k}.1", prev.splice(v, u, k)
        yield f"mean.{k}.1", update(u, mean[a:b], k)
        yield f"remove.{k}.1", update(v, -mean[a:b], k)
        zero = v.clone()
        zero[:, a:b] = 0
        yield f"drop.{k}.1", zero
    for k in ("h2", "h3"):
        yield f"only.{k}.1", prev.splice(u, v, k)
    d = v[:, 2:4].double() - u[:, 2:4].double()
    par, perp, rot, stats = components(d, mean[2:4])
    info.append(stats.tolist())
    yield "meanrot.1", update(u, rot)
    yield "project.1", update(u, par)
    yield "perp.1", update(u, perp)
    yield "removeproj.1", update(v, -par)
    yield "swapdelta.1", update(u, d.flip(1))
    recovered = update(u, par + perp)
    # Addition followed by rounding is not a safe inverse. Restore from capture.
    check(recovered.equal(prev.splice(u, v, "p2")), "recombined pair")
    recovered[:, 2:4] = u[:, 2:4]
    check(recovered.equal(u), "restore")
    yield "undo.1", recovered


def cross(layer, args, x, y, h, mean, info, path):
    table = {}
    lo, native = ref.projected(layer, args, x)
    check(lo.equal(y), "native")
    a = x.clone()
    a[:, -1] = h[:, -1]
    low, u = ref.projected(layer, args, a)
    high, v = ref.projected(layer, args, h)
    check(high[:, :60].equal(y[:, :60]), "prefix")
    table["high"] = high[:, 60:].contiguous().cpu()
    if not mean:
        mean.extend(archive(v.double() - u.double(), path))

    def replay(name, z, captured, sent, base):
        r, _ = ref.projected(layer, args, z, expected=captured, send=sent)
        check(r[:, :-1].equal(base[:, :-1]) and name not in table, "scope")
        table[name] = r[:, -1].contiguous().cpu()
        return r

    table["m0"] = lo[:, -1].contiguous().cpu()
    check(replay("m63", a, u, v, low)[:, -1].equal(high[:, -1]), "high replay")
    table["m48"] = low[:, -1].contiguous().cpu()
    for k, (start, end) in p.prior.PAIRS.items():
        z = native.clone()
        z[:, start:end] = 0
        replay(f"drop.{k}.0", x, native, z, y)
    # A fixed native last input must use its own high-prefix read, which
    # differs from v. Capture it separately for the two native-side routes.
    b = h.clone()
    b[:, -1] = x[:, -1]
    _, other = ref.projected(layer, args, b)
    replay("only.p2.0", x, native, prev.splice(native, other, "p2"), y)
    replay("rest.p2.0", x, native, prev.splice(other, native, "p2"), y)
    for name, sent in interventions(u, v, mean[0], info):
        r = replay(name, a, u, sent, low)
        if name == "undo.1":
            check(r.equal(low), "recovered output")
    return table


def finish(layer, args, x, y, table):
    high = x.clone()
    high[:, 60:] = table.pop("high").cuda()
    out = {}
    for k in p.ARMS[1:]:
        z = (high if k in ("m48", "m63") or k.endswith(".1") else x).clone()
        z[:, -1] = table.pop(k).cuda()
        if k in ("m0", "m63"):
            check(z.equal(high if k == "m63" else x), "natural input")
        r = g.st.forward(layer, args, z)
        if k == "m0":
            check(r.equal(y), "original")
        out[k] = r[:, -1].contiguous().cpu()
    check(not table, "states")
    return out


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
        dest.name == "pivot-791"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-readbasis-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-readbasis-tokens.json")[job]
    file = p.ROOT / "pivot-745" / p.bundle.NAME
    tool = p.bundle.Intervention(file)
    mean, info = [], []
    evidence = folder / f"basis-{job}.fp32"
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
        if 34 <= i <= 38:
            if i == 34:
                h = tool.apply(x, layer=34, direction="toCapital")
                h[:, 59] = x[:, 59]
            else:
                h = x.clone()
                h[:, 60:] = t.pop("high").cuda()
            if i < 38:
                u = g.st.forward(layer, args, h)
                check(u[:, :60].equal(y[:, :60]), "unchanged prefix")
                t["high"] = u[:, 60:].contiguous().cpu()
            else:
                t["table"] = cross(layer, args, x, y, h, mean, info, evidence)
        elif i == 39:
            t["paths"] = finish(layer, args, x, y, t.pop("table"))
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
    check(
        len(mean) == 2
        and len(info) == p.N
        and report["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "weight binding",
    )
    report.update(
        archive=mean[1],
        geometry=info,
        spec=p.spec(),
        undo_layers=40,
        fold=counts,
        artifact=p.bundle.SHA,
    )
    full.atomic(path, json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
