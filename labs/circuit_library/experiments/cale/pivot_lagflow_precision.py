"""Follow-up on study 786: replay explicit arithmetic in the real scan.

The original predeclared formula rounds after SiLU. Test one follow-up
hypothesis, rounding the convolution to BF16 before SiLU as well.
"""

import json
import sys
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_lagflow as p
from experiments.cale import pivot_lagflow_gpu as g
from experiments.cale.causal_stats import check

old, port, st, capture, arc = g.old, g.port, g.st, g.capture, g.arc
partner, refgpu = g.partner, g.refgpu
ARMS = (*p.BASE, *(f"m5.{a}" for a in p.BASE))
CALLS = tuple(
    len(p.ROWS) * (3 + 3 * int(i >= 34) + 4 * int(i in p.LEVELS) + 4 * int(i >= 36))
    for i in range(40)
)


def explicit(seq, weights, saved):
    check(
        seq.dtype == weights.dtype == saved.dtype == torch.bfloat16
        and seq.shape[1:] == weights.shape
        and weights.shape[1] == 4,
        "layout",
    )
    terms = [
        seq[:, :, j].float() * (saved if j == 2 else weights[:, j]).float()
        for j in range(4)
    ]
    raw = terms[0] + terms[1] + terms[2] + terms[3]
    return torch.nn.functional.silu(raw.bfloat16())


def count(actual, pred):
    a = (actual.float() - pred.float()).abs()
    return [
        [int(z.count_nonzero()), float(z.max()), float(z.double().square().sum())]
        for z in (a[:, :2048], a[:, 2048:])
    ]


def evaluate(layer, records, i, ref, saved, t):
    op = layer.linear_attn.conv1d
    fn = sys.modules[type(layer.linear_attn).__module__].causal_conv1d_forward
    data = {}
    for bits in range(4):
        for arm, (seq, native, rec) in records.items():
            other = records[partner[arm]][0]
            z = g.cross(seq, other, bits)
            live = rec["input"].clone()
            live[:, 2048:, 59:63] = z
            actual = fn(op, live, None, i, **rec["opts"])[:, 2048:, 62]
            if bits in (0, 3):
                check(
                    actual.equal(native if bits == 0 else records[partner[arm]][1]),
                    "factorial",
                )
            original = g.audit(z, actual, native, ref, saved)
            predicted = explicit(z, ref[2048:, 0], saved)
            t.setdefault("counts", []).append(original)
            t.setdefault("rounded", []).append(count(actual, predicted))
            if bits == 1:
                data[arm] = predicted
    return data


def inject(layer, b, z, i, kv):
    if i not in p.LEVELS:
        return st.forward(layer, b, z)
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    fn = owner.causal_conv1d_forward
    scan = owner.torch_chunk_gated_delta_rule
    state = []

    def conv(mod, t, cache, j, **kw):
        check(
            not state and j == i and mod is op.conv1d and cache is None, "convolution"
        )
        y = fn(mod, t, None, j, **kw).clone()
        y[:, 2048:, 62] = kv
        state.append(y)
        return y

    def verify(q, k, v, **kw):
        check(
            len(state) == 1
            and torch.cat([a.flatten(2) for a in (q, k, v)], 2).equal(
                state[0].transpose(1, 2)
            ),
            "actual scan",
        )
        state.append(True)
        return scan(q, k, v, **kw)

    with (
        patch.object(owner, "causal_conv1d_forward", conv),
        patch.object(owner, "torch_chunk_gated_delta_rule", verify),
    ):
        result = st.forward(layer, b, z)
    check(
        len(state) == 2
        and owner.causal_conv1d_forward is fn
        and owner.torch_chunk_gated_delta_rule is scan,
        "replay",
    )
    return result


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
        records = {}
        if i in p.LEVELS:
            for arm, z in sources.items():
                check(z[:, :61].equal(sources[partner[arm]][:, :61]), "shared 59,60")
                clean, rec = refgpu.g.refgpu.capture_scan(layer, b, z, i, audit=True)
                check(clean.equal(outputs[arm]), "natural capture")
                records[arm] = (
                    rec["input"][:, 2048:, 59:63].clone(),
                    rec["fed"][:, 2048:, 1].clone(),
                    rec,
                )
            rows = evaluate(layer, records, i, ref, saved, t)
        for arm, a in sources.items():
            name = "m5." + arm
            z = a if i == 36 else torch.cat((a[:, :62], prior.pop(name).cuda()), 1)
            next_state = inject(layer, b, z, i, rows[arm] if i in p.LEVELS else None)
            check(next_state[:, :62].equal(outputs[arm][:, :62]), "replay prefix")
            out[name] = (
                (next_state[:, -1] if i == 39 else next_state[:, 62:])
                .contiguous()
                .cpu()
            )
    check(not prior, "consumed")
    t["paths"] = out


def emit(lm, head, t, job):
    c, n = p.ROWS[t["n"]]
    ids = capture.labels({"b": t["b"], "n": n}, job, p.Panel(c))
    paths = t.pop("paths")
    paths["native"] = t["states"]["clean"][:, -1].contiguous()
    rows = []
    for name in ARMS:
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
        "rounded": t.pop("rounded"),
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
        dest.name == "pivot-786-precision"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-lagflow-inputs.json"),
        "new inputs",
    )
    token = preflight.read(p.ROOT / "pivot-lagflow-tokens.json")[job]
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
                ex.calls == CALLS[i] and ex.audits == ex.calls - 1 and ex.full == 1,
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
