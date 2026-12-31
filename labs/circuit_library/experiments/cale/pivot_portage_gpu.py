"""Single-input interventions. Per-input donor states are unavailable to this runner."""

import json

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_initials_gpu as g
from experiments.cale import pivot_portage as p
from experiments.cale.causal_stats import check


def changes(x, tool, d, side):
    sign = -1 if side else 1
    shift = sign * d
    bank = shift.reshape(-1, 2)
    y = tool.apply(x, layer=34, direction="toUppercase" if side else "toCapital")
    mean = y[:, 59:61].clone()
    a = x[:, 59:61].double()
    check(
        mean.equal((a + shift).to(x.dtype))
        and y[:, :59].equal(x[:, :59])
        and y[:, 61:].equal(x[:, 61:]),
        "loaded direction",
    )
    y[:, 59:61] = x[:, 59:61]
    check(x.equal(y), "restore")
    only59, only60 = shift.clone(), shift.clone()
    only59[1].zero_()
    only60[0].zero_()
    # Explicit directions use FP64, with one BF16 cast at the input to layer 34.
    vectors = {
        "only59": only59,
        "only60": only60,
        "negative": -shift,
        "rotation": torch.stack((-bank[:, 1], bank[:, 0]), -1).reshape_as(d),
        "swap": shift.flip(0),
        "scaled60": only60 * (d.norm() / only60.norm()),
    }
    # Store the independently loaded edit, never a view into the restored tensor.
    table = {k: (a + v).to(x.dtype) for k, v in vectors.items()}
    return {"mean": mean, **table}


def emit(lm, head, t, job):
    ids = torch.tensor(p.labels(job, t["n"]), device="cuda")
    fixed = torch.tensor([52, 34], device="cuda")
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
        dest.name == "pivot-753"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-portage-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-portage-tokens.json")[job]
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
            paths = t.setdefault("paths", {})
            edits = changes(x, tool, d, p.side(j)) if i == 34 else {}
            for k in p.ARMS[1:]:
                z = x.clone()
                if i == 34:
                    z[:, 59:61] = edits[k]
                else:
                    z[:, 59:] = paths.pop(k).cuda()
                u = g.st.forward(layer, args, z)
                check(u[:, :59].equal(y[:, :59]), "unchanged prefix")
                paths[k] = (u[:, 59:] if i < 39 else u[:, -1]).contiguous().cpu()
                del z, u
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
