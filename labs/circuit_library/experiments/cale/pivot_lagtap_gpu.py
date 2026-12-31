"""Cut and reinstall actual depthwise filter taps on paired trajectories."""

import json
import sys
from contextlib import contextmanager
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_lagtap as p
from experiments.cale import pivot_lagtap_archive as arc
from experiments.cale import pivot_scanwrites_gpu as g
from experiments.cale.causal_stats import check

old, port, st, capture = g.old, g.port, g.st, g.capture


def rotate(w):
    a = w.reshape(-1, 2)
    r = torch.stack((-a[:, 1], a[:, 0]), dim=1).flatten()
    check(
        torch.equal(
            a.double().square().sum(1), r.double().reshape(-1, 2).square().sum(1)
        )
        and ((a.double() * r.double().reshape(-1, 2)).sum(1) == 0).all(),
        "orthogonal",
    )
    return r


@contextmanager
def edited(weight, src, lag, kind, saved):
    check(
        lag in range(4) and weight.equal(src) and arc.coefficients(src).equal(saved),
        "before intervention",
    )
    region = {
        "kv": slice(2048, None),
        "k": slice(2048, 4096),
        "v": slice(4096, None),
        "rotate": slice(2048, None),
        "reload": slice(2048, None),
    }[kind]
    try:
        part = weight[region, 0, 3 - lag]
        part.zero_()
        check(not weight.equal(src) and not part.any(), "real deletion")
        if kind in ("rotate", "reload"):
            check(lag == 1, "archive tap")
            part.copy_(rotate(saved) if kind == "rotate" else saved)
        check(weight.equal(src) == (kind == "reload"), "edited coefficient")
        yield
    finally:
        weight.copy_(src)
        check(weight.equal(src), "weight restored")


def select(own, alternative, mode):
    if mode == "all":
        return alternative
    check(mode in ("rest", "row"), "scope")
    main, donor = (own, alternative) if mode == "row" else (alternative, own)
    mixed = main.clone()
    mixed[:, :, 62] = donor[:, :, 62]
    return mixed


def audit(conv, fn, i, records, ref, saved):
    x, z = records
    check(
        x["input"][:, :, :61].equal(z["input"][:, :, :61])
        and x["pre"][:, :, 1:].equal(z["pre"][:, :, 1:]),
        "only 61",
    )
    check(
        all(
            s[:, 1:].equal(t[:, 1:])
            for s, t in zip(x["rates"], z["rates"], strict=True)
        ),
        "later gates",
    )

    def results():
        return [fn(conv, row["input"], None, i, **row["opts"]) for row in records]

    def count(a, b):
        delta = a[:, 2048:, 62] != b[:, 2048:, 62]
        return torch.stack((delta[:, :2048].sum(1), delta[:, 2048:].sum(1)), dim=1)

    native = results()
    check(
        all(y[:, :, -3:].equal(r["fed"]) for y, r in zip(native, records, strict=True)),
        "reference filter",
    )
    diffs = [count(*native)]
    for lag in range(4):
        with edited(conv.weight, ref, lag, "kv", saved):
            changed = results()
            diffs.append(count(*changed))
    with edited(conv.weight, ref, 1, "reload", saved):
        restored = results()
    check(
        all(y.equal(h) for y, h in zip(native, restored, strict=True)),
        "archive filter replay",
    )
    diffs.append(count(*restored))
    cnt = torch.stack(diffs)
    check(not cnt[2].any() and (cnt[[0, 1, 3, 4, 5]] > 0).all(), "one-step dependence")
    return torch.stack([cnt.sum(1), cnt.amin(1), cnt.amax(1)], -1).cpu().tolist()


def replay(layer, b, x, i, edit, ref, saved):
    lag, mode, kind, levels = p.CUTS[edit]
    if i not in levels:
        return st.forward(layer, b, x)
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    fn = owner.causal_conv1d_forward
    scan = owner.torch_chunk_gated_delta_rule
    record = {}

    def conv(mod, t, cache, j, **kw):
        check(
            not record
            and cache is None
            and i == j
            and mod is op.conv1d
            and mod.groups == 8192
            and t.shape == (64, 8192, 64),
            "filter",
        )
        own = fn(mod, t, None, j, **kw)
        with edited(mod.weight, ref, lag, kind, saved):
            alt = fn(mod, t, None, j, **kw)
        check(
            own[:, :2048].equal(alt[:, :2048]) and own.equal(alt) == (kind == "reload"),
            "query unchanged",
        )
        y = select(own, alt, mode)
        record["emitted"] = y
        return y

    def delta(q, k, v, **kw):
        check(
            "delivered" not in record
            and torch.cat([a.flatten(2) for a in (q, k, v)], 2).equal(
                record["emitted"].transpose(1, 2)
            ),
            "actual scan inputs",
        )
        record["delivered"] = True
        return scan(q, k, v, **kw)

    with (
        patch.object(owner, "causal_conv1d_forward", conv),
        patch.object(owner, "torch_chunk_gated_delta_rule", delta),
    ):
        result = st.forward(layer, b, x)
    check(
        record.get("delivered")
        and owner.causal_conv1d_forward is fn
        and owner.torch_chunk_gated_delta_rule is scan,
        "restore hooks",
    )
    return result


def prepare(layer, b, a, d, last, i, ref, saved):
    x = a.clone()
    x[:, -1] = last
    z = x.clone()
    z[:, 61] = d[:, 61]
    clean, low = g.refgpu.capture_scan(layer, b, x, i, audit=True)
    _, high = g.refgpu.capture_scan(layer, b, z, i, audit=True)
    op = layer.linear_attn
    fn = sys.modules[type(op).__module__].causal_conv1d_forward
    counts = audit(op.conv1d, fn, i, (low, high), ref, saved)

    def group(row):
        y = row["fed"].transpose(1, 2)
        h = lambda t: t.reshape(64, -1, 128)
        return (
            h(y[:, 0, 2048:4096]),
            h(y[:, 0, 4096:]),
            row["rates"][0][:, 0],
            row["rates"][1][:, 0],
            h(y[:, 1, 2048:4096]),
            h(y[:, 1, 4096:]),
        )

    lo, hi = group(low), group(high)
    expected, _ = g.refgpu.capture_scan(layer, b, z, i, incoming=low["own"])
    check(
        g.forward(layer, b, x, base=lo, donor=hi, mask=63, undo=True).equal(clean),
        "history restored",
    )
    rot = list(hi)
    norms = []
    for j in (0, 1, 4, 5):
        rot[j], norm = g.rotate(lo[j], hi[j])
        norms.append(norm)
    return hi, rot, expected[:, -1].clone(), counts, torch.stack(norms).tolist()


def compact(full, shared=None):
    """Store an exactly shared causal prefix just once across the batch and arms."""
    if shared is None:
        shared = (full[:1, :40].contiguous().cpu(), full[:, 40:58].contiguous().cpu())
    package = (*shared, full[:, 58:].contiguous().cpu())
    check(expand(package, full.device).equal(full), "lossless prefix")
    return package


def expand(package, device):
    head, mid, tail = package
    return torch.cat(
        (
            head.to(device).expand(tail.shape[0], *head.shape[1:]),
            mid.to(device),
            tail.to(device),
        ),
        1,
    )


def advance(layer, b, x, other, t, i, native, ref, saved):
    prior = t.pop("paths", {})
    sources = {"native": x}
    outputs = {"native": native}
    out = {}
    for arm, sites in p.ORIGINS.items():
        if i == 34:
            z = capture.old.replace(x, other, sites)
            check(capture.old.replace(z, x, sites).equal(x), "inverse")
        else:
            z = torch.cat((x[:, :58], prior.pop(arm).cuda()), 1)
        y = st.forward(layer, b, z)
        check(y[:, : min(sites)].equal(native[:, : min(sites)]), "natural prefix")
        sources[arm], outputs[arm] = z, y
        out[arm] = (y[:, 58:] if i < 39 else y[:, -1]).contiguous().cpu()
    if i >= 36:
        for edit, (_, scope, _, _) in p.CUTS.items():
            shared = None
            local = scope == "row" or edit == "reload"
            for arm in p.BASE:
                name = f"{edit}.{arm}"
                a = sources[arm]
                if i == 36:
                    z = a
                elif local:
                    z = torch.cat((a[:, :62], prior.pop(name).cuda()), 1)
                else:
                    z = expand(prior.pop(name), a.device)
                y = replay(layer, b, z, i, edit, ref, saved)
                if scope == "row":
                    check(y[:, :62].equal(outputs[arm][:, :62]), "local prefix")
                if edit == "reload":
                    check(y.equal(outputs[arm]), "whole-layer archive replay")
                if i == 39:
                    out[name] = y[:, -1].contiguous().cpu()
                elif local:
                    out[name] = y[:, 62:].contiguous().cpu()
                else:
                    out[name] = compact(y, shared)
                    shared = out[name][:2]
        for bg, (lo, hi) in p.PAIRS.items():
            a, d = sources[lo], sources[hi]
            check(a[:, :61].equal(d[:, :61]), "matched history")
            if i in p.LEVELS:
                last = a[:, -1] if i == 36 else prior[f"{bg}.63"].cuda()
                h, r, expected, counts, norm = prepare(
                    layer, b, a, d, last, i, ref, saved
                )
                t.setdefault("counts", []).append(counts)
                t.setdefault("norms", []).append(norm)
            for m in p.HISTORY:
                name = f"{bg}.{m}"
                z = a.clone()
                if i > 36:
                    z[:, -1] = prior.pop(name).cuda()
                if i in p.LEVELS:
                    y = g.forward(layer, b, z, donor=r if m < 0 else h, mask=m)
                    if m == 63:
                        check(y[:, -1].equal(expected), "history endpoint")
                else:
                    y = st.forward(layer, b, z)
                out[name] = y[:, -1].contiguous().cpu()
    check(not prior, "routes")
    t["paths"] = out


def emit(lm, head, t, job):
    c, n = p.ROWS[t["n"]]
    ids = capture.labels({"b": t["b"], "n": n}, job, p.Panel(c))
    paths = t.pop("paths")
    paths["native"] = t["states"]["clean"][:, -1].contiguous()
    rows = []
    for name in p.ARMS:
        logits = capture.old.raw(lm, head, paths.pop(name).cuda())
        if name == "native":
            digest = old.pre.digest(logits)
        rows.append(capture.scores(logits, ids))
    check(not paths, "outputs")
    t["out"] = {
        "ids": ids.tolist(),
        "nativeHash": digest,
        "scores": torch.stack(rows).tolist(),
        "counts": t.pop("counts"),
        "norms": t.pop("norms"),
    }


def evolve(layer, lm, head, i, pair, job, ref, saved):
    sources = [t["states"]["clean"].cuda() for t in pair]
    a, h = sources
    check(a[:, :18].equal(h[:, :18]) and (a[:, 18] != h[:, 18]).any(-1).all(), "word")
    if i == 0:
        check(a[:, 19:].equal(h[:, 19:]), "embedding")
    for j, t in enumerate(pair):
        x, other = sources[j], sources[1 - j]
        b, rb = t["b"]
        native = st.forward(layer, b, x)
        roll = st.forward(layer, rb, t["roll"])
        check(native.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = native.cpu()
        t["roll"] = roll.cpu()
        if i >= 34:
            advance(layer, b, x, other, t, i, native, ref, saved)
        check(st.forward(layer, b, x).equal(native), "restored")
        if i == 39:
            emit(lm, head, t, job)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-771"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-lagtap-inputs.json"),
        "new inputs",
    )
    token = preflight.read(p.ROOT / "pivot-lagtap-tokens.json")[job]
    reference = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buf, counts, weights = {}, [], []
    archive = arc.load(folder / arc.NAME, p.SHA)
    ref = saved = None
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == token, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n, ref, saved
        row = n % len(p.ROWS)
        check(n // len(p.ROWS) == i and (layer.ple is not None) == (i == 1), "layer")
        n += 1
        if not row:
            layer.mlp.experts = old.grid.Fold(layer.mlp.experts.ex)
            check(not buf, "buffer")
            if i in p.LEVELS:
                k = preflight.PREFIX + f"{i}.linear_attn.conv1d.weight"
                ref = pack_model.tensor(source, index, k).cpu().clone()
                weights.append(old.pre.digest(ref))
                ref = ref.cuda()
                saved = archive[p.LEVELS.index(i)].cuda()
                check(arc.coefficients(ref).equal(saved), "source vs file")
                check(
                    ref.dtype == torch.bfloat16
                    and layer.linear_attn.conv1d.weight.equal(ref),
                    "weights",
                )
        t["n"] = row
        if row % 4 < 2:
            buf[row] = t
        else:
            peer = buf.pop(row - 2)
            diff = peer["b"][0]["x"] != t["b"][0]["x"]
            check(diff[:, 18].all() and int(diff.sum()) == 64, "one word")
            evolve(layer, lm, head, i, [peer, t], job, ref, saved)
        if row == len(p.ROWS) - 1:
            ex = layer.mlp.experts
            check(
                ex.calls == p.CALLS[i] and ex.audits == ex.calls - 1 and ex.full == 1,
                "expert coverage",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            if i in p.LEVELS:
                check(layer.linear_attn.conv1d.weight.equal(ref), "filter restored")
                ref = None
            print("completed", i, flush=True)

    result = port.compute(packed, source, job, step, prompts=inputs)
    check(
        n == 40 * len(p.ROWS)
        and not buf
        and result["tokens"] == token
        and all(result[k] == reference[k] for k in ("source", "weights", "prior")),
        "checkpoint",
    )
    result.update(
        spec=p.spec(),
        undo_layers=40,
        fold=counts,
        filters=weights,
        archive=arc.digest(folder / arc.NAME),
    )
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
