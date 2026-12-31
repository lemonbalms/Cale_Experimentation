"""Reconstruct both suffixes using only live and archived signals across the cut."""

import json
import sys
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_lagtap_gpu as refgpu
from experiments.cale import pivot_writebridge as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lagflow_precision import explicit

old, port, st, capture, arc = (
    refgpu.old,
    refgpu.port,
    refgpu.st,
    refgpu.capture,
    refgpu.arc,
)
partner = {k: l for a, b in p.PAIRS.values() for k, l in ((a, b), (b, a))}


# Only this boundary is supplied by the source or donor at layers 36 and 38.
# The current suffix 62:64 always belongs to the running route.
EDGES = {
    "k61": (slice(2048, 4096), 61),
    "v61": (slice(4096, None), 61),
    "v62": (slice(4096, None), 62),
    "k62": (slice(2048, 4096), 62),
    "q62": (slice(None, 2048), 62),
    "end": (slice(None), 63),
}


def mix(a, b, mode, p=p):
    out = a.clone()
    norms = []
    for key in p.MODES[mode]:
        if key not in EDGES:
            continue
        span, pos = EDGES[key]
        y = b[:, span, pos]
        if mode in p.ROTATE:
            y, norm = refgpu.g.rotate(a[:, span, pos], y)
            norms.append(norm)
        out[:, span, pos] = y
    if mode == "undo":
        out[:, :, 61:] = a[:, :, 61:]
    return out, torch.stack(norms).sum(0) if norms else None


def gates(rates, donor, mode, p=p):
    if "rates" not in p.MODES[mode]:
        return rates
    out = tuple(a.clone() for a in rates)
    for a, x, y in zip(rates, out, donor, strict=True):
        x[:, 61] = y
        if mode == "undo":
            x[:, 61] = a[:, 61]
    return out


def transfer(layer, b, x, mode, i, records, arm, ref, saved, logs, p=p):
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    fn = owner.causal_conv1d_forward
    scan = owner.torch_chunk_gated_delta_rule
    own = records[arm]
    donor = records[partner[arm]]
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
            "convolution",
        )
        check(t[:, :, 61].equal(own[0]), "fixed source row")
        a = fn(mod, t, None, i, **kw)
        change = t.clone()
        change[:, :, 61] = donor[0]
        z = fn(mod, change, None, i, **kw)
        check(a[:, :, 61].equal(own[1]) and z[:, :, 61].equal(donor[1]), "direct row")
        # Recompute the lag edge with an independent 24 KiB archive and
        # a literal four-term sum using the actual, possibly hybrid current row.
        manual = explicit(change[:, 2048:, 59:63], ref[2048:, 0], saved)
        check(manual.equal(z[:, 2048:, 62]), "numerical replay")
        z[:, 2048:, 62] = manual
        out, norm = mix(a, z, mode, p)
        if norm is not None:
            logs["norms"].append(norm.tolist())
        if mode in ("m0", "undo"):
            check(out.equal(a), "untouched convolution")
        rec["emitted"] = out
        return out

    def delta(q, k, v, *, g, beta, **kw):
        check(
            "scan" not in rec
            and torch.cat([s.flatten(2) for s in (q, k, v)], 2).equal(
                rec["emitted"].transpose(1, 2)
            ),
            "scan inputs",
        )
        check(g[:, 61].equal(own[2]) and beta[:, 61].equal(own[3]), "base rates")
        g1, b1 = gates((g, beta), donor[2:], mode, p)
        if mode == "undo":
            check(g.equal(g1) and beta.equal(b1), "restored rates")
        rec["scan"] = True
        return scan(q, k, v, g=g1, beta=b1, **kw)

    with (
        patch.object(owner, "causal_conv1d_forward", conv),
        patch.object(owner, "torch_chunk_gated_delta_rule", delta),
    ):
        y = st.forward(layer, b, x)
    check(
        rec.get("scan")
        and owner.causal_conv1d_forward is fn
        and owner.torch_chunk_gated_delta_rule is scan,
        "unhook",
    )
    return y


def complement(mode):
    if mode in p.GRID:
        return "m" + str(31 ^ int(mode[1:]))
    if mode in p.SPLIT:
        return mode[3:] if mode.startswith("no_") else "no_" + mode
    raise ValueError(mode)


def default_tail(a, donor, mode, edges, log, *, arm=None):
    return (donor if mode != "undo" and "early" in edges else a)[:, 62:]


def suffix(
    layer, b, t, i, ref, saved, sources, outputs, prior, out, p=p, initial=default_tail
):
    records = {}
    if i in p.LEVELS:
        for arm, z in sources.items():
            check(z[:, :61].equal(sources[partner[arm]][:, :61]), "shared prefix")
            clean, rec = refgpu.g.refgpu.capture_scan(layer, b, z, i, audit=True)
            check(clean.equal(outputs[arm]), "natural capture")
            records[arm] = (
                rec["pre"][:, :, 0].clone(),
                rec["fed"][:, :, 0].clone(),
                *(a[:, 0].clone() for a in rec["rates"]),
            )
            del clean, rec
        t.setdefault("norms", [])
    for mode, edges in p.MODES.items():
        for arm, a in sources.items():
            name = f"{mode}.{arm}"
            donor = sources[partner[arm]]
            if i == 36:
                tail = initial(a, donor, mode, edges, t, arm=arm)
            else:
                tail = prior.pop(name).cuda()
            prefix = (
                donor
                if i not in p.LEVELS and mode != "undo" and "other" in edges
                else a
            )
            z = torch.cat((prefix[:, :62], tail), 1)
            if i in p.LEVELS:
                y = transfer(layer, b, z, mode, i, records, arm, ref, saved, t, p)
            else:
                y = st.forward(layer, b, z)
            check(y[:, :61].equal(outputs[arm][:, :61]), "stable prefix")
            if mode in ("m0", "undo"):
                check(y.equal(outputs[arm]), "restored whole output")
            if mode == "m31":
                check(y[:, 62:].equal(outputs[partner[arm]][:, 62:]), "closed cut")
            out[name] = y[:, 62:].contiguous().cpu()
    count = 0
    for mode in (*p.GRID, *p.SPLIT):
        for lo, hi in p.PAIRS.values():
            check(
                out[mode + "." + lo].equal(out[complement(mode) + "." + hi]),
                "opposite suffix",
            )
            count += 1
    t.setdefault("checks", []).append(count)
    if i == 39:
        for mode in p.MODES:
            for arm in p.BASE:
                k = mode + "." + arm
                out[k] = out[k][:, -1].clone()


def advance(
    layer,
    b,
    x,
    other,
    t,
    i,
    native,
    ref,
    saved,
    p=p,
    initial=default_tail,
    observe=None,
):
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
    if observe is not None and i in (34, 35):
        observe(layer, b, i, t, sources, outputs)
    if i >= 36:
        suffix(layer, b, t, i, ref, saved, sources, outputs, prior, out, p, initial)
    check(not prior, "consumed")
    t["paths"] = out


def emit(lm, head, t, job, p=p):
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
        "checks": t.pop("checks"),
        "norms": t.pop("norms"),
    }


def evolve(
    layer, lm, head, i, pair, job, ref, saved, p=p, initial=default_tail, observe=None
):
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
            advance(layer, b, x, other, t, i, native, ref, saved, p, initial, observe)
        check(st.forward(layer, b, x).equal(native), "restored")
        if i == 39:
            emit(lm, head, t, job, p)


@torch.inference_mode()
def run(
    dest,
    packed,
    source,
    folder,
    job,
    *,
    p=p,
    initial=default_tail,
    observe=None,
    cohort=None,
    number=796,
    tag="writebridge",
):
    check(set(p.BASE) == set(partner), "same four endpoints")
    check(
        p.PAIRS == refgpu.p.PAIRS
        and p.LEVELS == (36, 38)
        and {"m0", "m31"} <= p.GRID.keys(),
        "shared cut",
    )
    label = "" if cohort is None else f"{cohort}-"
    path = dest / f"chain-{label}{job}.json"
    check(
        dest.name == f"pivot-{number}"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / f"pivot-{tag}-inputs.json"),
        "new inputs",
    )
    tokens = preflight.read(p.ROOT / f"pivot-{tag}-tokens.json")
    token = (tokens if cohort is None else tokens[cohort])[job]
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
            evolve(layer, lm, head, i, [peer, t], job, ref, saved, p, initial, observe)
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
