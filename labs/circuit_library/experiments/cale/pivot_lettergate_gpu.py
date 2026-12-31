"""Real prefix-dependent head contributions and checkpoint-restored column deletions."""

import json
from contextlib import contextmanager

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_initials_gpu as g
from experiments.cale import pivot_lettergate as p
from experiments.cale.causal_stats import check


def mix(low, high, mask):
    keep = low.clone()
    for j in range(4):
        if mask & (1 << j):
            keep[:, j * 8 : j * 8 + 8] = high[:, j * 8 : j * 8 + 8]
    return keep


@contextmanager
def lesion(weight, source, j):
    check(
        0 <= j < 4
        and weight.shape == source.shape
        and weight.shape[1] == 4096
        and weight.dtype == source.dtype == torch.bfloat16
        and weight.equal(source),
        "projection identity",
    )
    a = j * 1024
    b = a + 1024
    try:
        weight[:, a:b].zero_()
        check(
            not weight[:, a:b].any()
            and weight[:, :a].equal(source[:, :a])
            and weight[:, b:].equal(source[:, b:])
            and not weight.equal(source),
            "only eight heads",
        )
        yield
    finally:
        weight.copy_(source)
        check(weight.equal(source), "projection restore")


def projected(layer, args, x, *, expected=None, send=None):
    seen = []

    def hook(module, inputs):
        check(not seen and len(inputs) == 1, "one projection")
        h = inputs[0]
        bank = h.reshape(64, 64, 32, 128)
        seen.append(bank[:, -1].clone())
        if send is not None:
            check(expected.equal(seen[0]), "low prefix read")
            z = bank.clone()
            z[:, -1] = send
            return (z.reshape_as(h),)

    with layer.linear_attn.out_proj.register_forward_pre_hook(hook):
        y = g.st.forward(layer, args, x)
    check(len(seen) == 1, "projection")
    return y, seen[0]


def cross(layer, args, x, y, h, source):
    op = layer.linear_attn.out_proj
    out = {}
    endpoints = {}
    for side in (0, 1):
        a = x.clone()
        b = h.clone()
        if side:
            a[:, -1] = h[:, -1]
        else:
            b[:, -1] = x[:, -1]
        lo, u = projected(layer, args, a)
        hi, v = projected(layer, args, b)
        if side == 0:
            check(lo.equal(y), "low endpoint")
        endpoints[side] = hi if side else lo
        for mask in range(16):
            sent = mix(u, v, mask)
            z, _ = projected(layer, args, a, expected=u, send=sent)
            check(z[:, :63].equal(lo[:, :63]), "projection scope")
            if mask in (0, 15):
                check(
                    z[:, -1].equal((lo if mask == 0 else hi)[:, -1]),
                    "last read endpoint",
                )
            out[mask + 16 * side] = z[:, -1].contiguous().cpu()
    check(endpoints[1][:, :60].equal(y[:, :60]), "shift scope")
    out["high"] = endpoints[1][:, 60:].contiguous().cpu()
    for j in range(4):
        with lesion(op.weight, source, j):
            for side, z in enumerate((x, h)):
                out[f"drop{j}.{side}"] = g.st.forward(layer, args, z).cpu()
        for side, z in enumerate((x, h)):
            check(
                g.st.forward(layer, args, z).equal(endpoints[side]),
                "post-lesion replay",
            )
    return out


def finish(layer, args, x, y, table):
    out = {}
    for k in p.CUTS:
        z = x.clone()
        if k & 32:
            z[:, 60:] = table["high"].cuda()
        z[:, -1] = table[k & 31].cuda()
        if k == 63:
            check(z[:, 60:].cpu().equal(table["high"]), "unrestricted high input")
        v = g.st.forward(layer, args, z)
        if k == 0:
            check(v.equal(y), "unrestricted low output")
        out[f"m{k}"] = v[:, -1].contiguous().cpu()
    for name in p.WEIGHTS:
        out[name] = (
            g.st.forward(layer, args, table.pop(name).cuda())[:, -1].contiguous().cpu()
        )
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
        dest.name == "pivot-766"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-lettergate-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-lettergate-tokens.json")[job]
    file = p.ROOT / "pivot-745" / p.bundle.NAME
    tool = p.bundle.Intervention(file)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    source38 = None
    energy = []
    anchor = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    counts = []
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == tokens, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n, source38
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
                energy.extend(
                    source38.double().reshape(-1, 4, 1024).square().sum((0, 2)).tolist()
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
                t["table"] = cross(layer, args, x, y, h, source38)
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
        len(energy) == 4
        and report["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "weight binding",
    )
    report.update(
        energy=energy, spec=p.spec(), undo_layers=40, fold=counts, artifact=p.bundle.SHA
    )
    full.atomic(path, json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
