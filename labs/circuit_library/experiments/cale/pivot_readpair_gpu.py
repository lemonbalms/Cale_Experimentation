"""Measure paired reads and restore the targeted projection columns from disk."""

import json
from contextlib import contextmanager
from hashlib import sha256

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_lettergate_gpu as ref
from experiments.cale import pivot_readpair as p
from experiments.cale.causal_stats import check

g = ref.g


def archive(source, file):
    block = source[:, 256:512].contiguous().cpu()
    check(block.dtype == torch.bfloat16 and block.shape[1] == 256, "p2 archive")
    data = block.view(torch.uint8).numpy().tobytes()
    with file.open("xb") as f:
        f.write(data)
    raw = file.read_bytes()
    check(raw == data, "archive bytes")
    z = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape_as(block).clone()
    check(z.equal(block), "archive values")
    return z.to(source.device), {
        "bytes": len(data),
        "sha": sha256(raw).hexdigest(),
        "rows": len(block),
    }


def splice(a, b, k):
    check(a.shape == b.shape and a.shape[-2:] == (32, 128), "read layout")
    i, j = p.SETS[k]
    out = a.clone()
    out[:, i:j] = b[:, i:j]
    return out


def changed(source, k):
    check(source.shape[-1] == 4096, "projection")
    a, b = p.EDIT[k]
    z = source.clone()
    part = z[..., 128 * a : 128 * b]
    if k == "swap":
        part.copy_(part.roll(128, -1))
    else:
        part.zero_()
    return z


@contextmanager
def lesion(weight, source, k, stored):
    check(
        weight.dtype == source.dtype == torch.bfloat16
        and weight.equal(source)
        and stored.equal(source[:, 256:512]),
        "projection identity",
    )
    a, b = p.EDIT[k]
    part = slice(a * 128, b * 128)
    target = changed(source, k)
    try:
        weight[:, part].copy_(target[:, part])
        check(weight.equal(target) and not weight.equal(source), "limited lesion")
        yield
    finally:
        weight[:, part].copy_(stored if k == "p2" else source[:, part])
        check(weight.equal(source), "restore")


def cross(layer, args, x, y, h, source, stored, audits):
    out = {}
    for side, z in enumerate((x, h)):
        a, b = x.clone(), h.clone()
        a[:, -1] = z[:, -1]
        b[:, -1] = z[:, -1]
        lo, u = ref.projected(layer, args, a)
        hi, v = ref.projected(layer, args, b)
        native = hi if side else lo
        if side:
            check(native[:, :60].equal(y[:, :60]), "untouched")
            out["high"] = native[:, 60:].contiguous().cpu()
        else:
            check(lo.equal(y), "low")
        for offset, sent, expected in ((0, u, lo), (15, v, hi)):
            r, _ = ref.projected(layer, args, a, expected=u, send=sent)
            check(
                r[:, :-1].equal(lo[:, :-1]) and r[:, -1].equal(expected[:, -1]),
                "endpoint",
            )
            out[f"m{48 * side + offset}"] = r[:, -1].contiguous().cpu()
        for k in p.SETS:
            for mode, sent in (("only", splice(u, v, k)), ("rest", splice(v, u, k))):
                r, _ = ref.projected(layer, args, a, expected=u, send=sent)
                check(r[:, :-1].equal(lo[:, :-1]), "cross scope")
                out[f"{mode}.{k}.{side}"] = r[:, -1].contiguous().cpu()
        for k in p.EDIT:
            read = v if side else u
            sent = changed(read.flatten(1), k).reshape_as(read)
            hook, _ = ref.projected(layer, args, z, expected=read, send=sent)
            check(hook[:, :-1].equal(native[:, :-1]), "unchanged prefix")
            with lesion(layer.linear_attn.out_proj.weight, source, k, stored):
                edited = g.st.forward(layer, args, z)
            check(g.st.forward(layer, args, z).equal(native), "restored replay")
            diff = (edited[:, -1].float() - hook[:, -1].float()).abs()
            if k == "swap":
                # Changing FP summation order can break exact commutation. Record failures.
                audits.append([int(diff.count_nonzero()), float(diff.max())])
            else:
                check(not diff.any(), "physical vs hook")
            out[f"drop.{k}.{side}"] = edited[:, -1].contiguous().cpu()
    return out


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
        dest.name == "pivot-781"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-readpair-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-readpair-tokens.json")[job]
    file = p.ROOT / "pivot-745" / p.bundle.NAME
    tool = p.bundle.Intervention(file)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    source38 = None
    energy = []
    file_info, audits = {}, []
    stored = None
    anchor = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    counts = []
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == tokens, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n, source38, stored
        j = n % p.N
        check(n // p.N == i and (layer.ple is not None) == (i == 1), "layer order")
        n += 1
        if not j:
            layer.mlp.experts = g.grid.Fold(layer.mlp.experts.ex)
            if i == 38:
                name = preflight.PREFIX + "38.linear_attn.out_proj.weight"
                source38 = pack_model.tensor(source, index, name).cpu().clone().cuda()
                check(
                    source38.equal(layer.linear_attn.out_proj.weight), "archived weight"
                )
                stored, info = archive(source38, folder / f"p2-{job}.bf16")
                file_info.update(info)
                energy.extend(
                    source38.double().reshape(-1, 32, 128).square().sum((0, 2)).tolist()
                )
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
                t["table"] = cross(layer, args, x, y, h, source38, stored, audits)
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
        len(energy) == 32
        and len(audits) == p.N * 2
        and report["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "weight binding",
    )
    report.update(
        archive=file_info,
        swaps=audits,
        energy=energy,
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
