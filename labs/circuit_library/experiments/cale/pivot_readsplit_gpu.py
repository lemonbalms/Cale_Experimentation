"""Match the physical deletion against restricted projection inputs and exact heads."""

import json

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_lettergate_gpu as ref
from experiments.cale import pivot_readsplit as p
from experiments.cale.causal_stats import check

g = ref.g


def lesion(h, mode, j):
    check(0 <= j < 4 and mode in ("last", "prefix") and h.shape[-1] == 4096, "scope")
    z = h.clone()
    rows = slice(-1, None) if mode == "last" else slice(None, -1)
    z[:, rows, j * 1024 : (j + 1) * 1024] = 0
    return z


def splice(a, b, j):
    check(0 <= j < 32 and a.shape == b.shape and a.shape[-2:] == (32, 128), "head")
    z = a.clone()
    z[:, j] = b[:, j]
    return z


def split(layer, args, z, mode, j):
    seen = []

    def hook(module, inputs):
        check(len(inputs) == 1 and not seen, "single projection")
        seen.append(1)
        return (lesion(inputs[0], mode, j),)

    with layer.linear_attn.out_proj.register_forward_pre_hook(hook):
        y = g.st.forward(layer, args, z)
    check(len(seen) == 1, "scope")
    return y


def join(native, deleted, mode):
    check(mode in ("last", "prefix"), "site")
    a, b = (native, deleted) if mode == "last" else (deleted, native)
    return torch.cat((a[:, :-1], b[:, -1:]), 1)


def cross(layer, args, x, y, h, source):
    out = ref.cross(layer, args, x, y, h, source)
    for side, z in enumerate((x, h)):
        a = x.clone()
        b = h.clone()
        a[:, -1] = z[:, -1]
        b[:, -1] = z[:, -1]
        lo, u = ref.projected(layer, args, a)
        hi, v = ref.projected(layer, args, b)
        native = hi if side else lo
        if side:
            check(hi[:, 60:].cpu().equal(out["high"]), "high")
        else:
            check(y.equal(lo), "low")
        for j in range(4):
            old = out[f"drop{j}.{side}"].cuda()
            for mode in ("last", "prefix"):
                r = split(layer, args, z, mode, j)
                # Avoid retaining 16 redundant four-stream tensors per batch.
                check(r.equal(join(native, old, mode)), "physical split")
        for j in range(32):
            sent = splice(u, v, j) if side else splice(v, u, j)
            r, _ = ref.projected(layer, args, a, expected=u, send=sent)
            check(r[:, :-1].equal(lo[:, :-1]), "single scope")
            name = ("add" if side else "omit") + str(j)
            out[name] = r[:, -1].contiguous().cpu()
    return out


def finish(layer, args, x, y, table):
    endpoints = {k: table[k] for k in p.w.WEIGHTS}
    out = ref.finish(layer, args, x, y, table)
    high = x.clone()
    high[:, 60:] = table["high"].cuda()
    for side, native in enumerate((x, high)):
        for j in range(4):
            deleted = endpoints.pop(f"drop{j}.{side}").cuda()
            for mode in ("last", "prefix"):
                z = join(native, deleted, mode)
                out[f"{mode}{j}.{side}"] = (
                    g.st.forward(layer, args, z)[:, -1].contiguous().cpu()
                )
    for label in p.SINGLE:
        z = x.clone()
        if label.startswith("add"):
            z[:, 60:] = table["high"].cuda()
        z[:, -1] = table.pop(label).cuda()
        out[label] = g.st.forward(layer, args, z)[:, -1].contiguous().cpu()
    check(set(out) == set(p.ARMS[1:]), "labels")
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
        dest.name == "pivot-776"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-readsplit-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-readsplit-tokens.json")[job]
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
