"""Causal filter edges with fixed background, free propagation and physical controls."""

import json
import sys
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_lagflow as p
from experiments.cale import pivot_lagtap_gpu as refgpu
from experiments.cale.causal_stats import check

old, port, st, capture, arc = (
    refgpu.old,
    refgpu.port,
    refgpu.st,
    refgpu.capture,
    refgpu.arc,
)
partner = {k: l for a, b in p.PAIRS.values() for k, l in ((a, b), (b, a))}


def arithmetic(seq, ref, saved):
    """Four products in time order, using the actual reloaded one-step tap."""
    check(
        seq.shape[-1] == 4
        and saved.numel() == seq.shape[1]
        and ref.shape == (seq.shape[1], 4),
        "tap input",
    )
    w = ref.float().clone()
    w[:, 2] = saved
    out = seq[:, :, 0].float() * w[:, 0]
    for i in (1, 2, 3):
        out = out + seq[:, :, i].float() * w[:, i]
    return torch.nn.functional.silu(out).to(seq.dtype)


def cross(seq, other, bits):
    check(seq.shape == other.shape and bits in range(4), "local factorial")
    z = seq.clone()
    for j in range(2):
        if bits & (1 << j):
            z[:, :, 2 + j] = other[:, :, 2 + j]
    return z


def choose(live, own, donor, mode, i, logs):
    check(
        live[:, :, :3].equal(own[:, :, :3]) and own[:, :, :2].equal(donor[:, :, :2]),
        "common history",
    )
    if mode in p.FROZEN:
        bits = int(mode[1:]) >> (2 * p.LEVELS.index(i)) & 3
        return cross(own, donor, bits)
    check(mode in p.FREE, "edge")
    z = live.clone()
    if mode == "layer36" and i == 38:
        return z
    if mode == "turn":
        z[:, :, 2], norm = refgpu.g.rotate(own[:, :, 2], donor[:, :, 2])
        logs["norms"].append(norm.cpu().tolist())
    else:
        span = {"key": slice(None, 2048), "value": slice(2048, None)}.get(
            mode, slice(None)
        )
        z[:, span, 2] = donor[:, span, 2]
        if mode == "undo":
            check(not z.equal(live), "real change")
            z[:, :, 2] = own[:, :, 2]
            check(z.equal(live), "inverse")
    return z


def audit(seq, observed, base, ref, saved):
    x = arithmetic(seq, ref[2048:, 0], saved)
    check(x.shape == observed.shape and x.dtype == observed.dtype, "dtype")

    def sums(v):
        return torch.stack((v[:, :2048].sum(), v[:, 2048:].sum()))

    err = (observed.float() - x.float()).abs()
    change = observed.float() - base.float()
    return torch.stack(
        [
            sums(err > 0),
            sums(err.double().square()),
            sums(observed.double().square()),
            torch.stack((err[:, :2048].max(), err[:, 2048:].max())),
            sums(change != 0),
            sums(change.double().square()),
        ],
        -1,
    ).tolist()


def transfer(layer, b, x, mode, i, records, arm, ref, saved, logs):
    if i not in p.LEVELS:
        return st.forward(layer, b, x)
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    fn = owner.causal_conv1d_forward
    scan = owner.torch_chunk_gated_delta_rule
    own, native = records[arm]
    other, opposite = records[partner[arm]]
    rec = {}

    def conv(mod, t, cache, j, **kw):
        check(
            not rec
            and mod is op.conv1d
            and mod.bias is None
            and mod.groups == 8192
            and j == i
            and cache is None
            and kw.get("activation") == "silu"
            and mod.weight.equal(ref),
            "live convolution",
        )
        natural = fn(mod, t, None, i, **kw)
        seq = choose(t[:, 2048:, 59:63], own, other, mode, i, logs)
        change = t.clone()
        change[:, 2048:, 59:63] = seq
        v = fn(mod, change, None, i, **kw)[:, 2048:, 62]
        if mode in p.FROZEN:
            m = int(mode[1:])
            index = p.LEVELS.index(i) * 2
            bits = (m >> index) & 3
            if bits in (0, 3):
                check(v.equal(native if bits == 0 else opposite), "clamp")
            if m == bits << index:
                logs["counts"].append(audit(seq, v, native, ref, saved))
        out = natural.clone()
        out[:, 2048:, 62] = v
        check(
            out[:, :2048].equal(natural[:, :2048])
            and out[:, :, :62].equal(natural[:, :, :62])
            and out[:, :, 63].equal(natural[:, :, 63]),
            "only K,V at 62",
        )
        rec["emitted"] = out
        return out

    def delta(q, k, v, **kw):
        check(
            "scan" not in rec
            and torch.cat([a.flatten(2) for a in (q, k, v)], 2).equal(
                rec["emitted"].transpose(1, 2)
            ),
            "scan inputs",
        )
        rec["scan"] = True
        return scan(q, k, v, **kw)

    with (
        patch.object(owner, "causal_conv1d_forward", conv),
        patch.object(owner, "torch_chunk_gated_delta_rule", delta),
    ):
        result = st.forward(layer, b, x)
    check(
        rec.get("scan")
        and owner.causal_conv1d_forward is fn
        and owner.torch_chunk_gated_delta_rule is scan,
        "unhook",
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
                )
                del clean, rec
            t.setdefault("norms", [])
            t.setdefault("counts", [])
        for mode in p.MODES:
            shared = None
            local = mode not in ("rest", "all1")
            for arm, a in sources.items():
                name = f"{mode}.{arm}"
                if i == 36:
                    z = a
                elif local:
                    z = torch.cat((a[:, :62], prior.pop(name).cuda()), 1)
                else:
                    z = refgpu.expand(prior.pop(name), a.device)
                if mode in p.PHYSICAL:
                    y = refgpu.replay(layer, b, z, i, mode, ref, saved)
                else:
                    y = transfer(layer, b, z, mode, i, records, arm, ref, saved, t)
                if local:
                    check(y[:, :62].equal(outputs[arm][:, :62]), "shared prefix")
                if mode in ("m0", "undo", "reload"):
                    check(y.equal(outputs[arm]), "exact restoration")
                if i == 39:
                    out[name] = y[:, -1].contiguous().cpu()
                elif local:
                    out[name] = y[:, 62:].contiguous().cpu()
                else:
                    out[name] = refgpu.compact(y, shared)
                    shared = out[name][:2]
    check(not prior, "consumed")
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
        dest.name == "pivot-786"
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
