"""Confine one edge to the last filter output, or remove only that edge."""

import json
import sys
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_last_reads_gpu as old
from experiments.cale import pivot_scanways as p
from experiments.cale.causal_stats import check

st, port, capture = old.st, old.port, old.capture


def merge(x, last):
    y = x.clone()
    y[:, :, -1] = last
    return y


def tap_audit(conv, fn, inputs, i, opts, ref, expected):
    """Use an independently loaded checkpoint copy, always restored on exit."""
    check(conv.weight.equal(ref) and ref.shape == (8192, 1, 4), "source taps")

    def evaluate():
        return [fn(conv, h, None, i, **opts)[:, :, -1].clone() for h in inputs]

    def distinct(a, b):
        return int((a != b).sum())

    changed = []
    try:
        for tap in (1, 0):
            conv.weight[:, :, tap].zero_()
            changed.append(distinct(*evaluate()))
            conv.weight.copy_(ref)
    finally:
        conv.weight.copy_(ref)
    restored = evaluate()
    check(
        all(x.equal(y) for x, y in zip(restored, expected, strict=True)),
        "filter restore",
    )
    original = distinct(*restored)
    check(changed[0] == 0 and changed[1] > 0 and original > 0, "lag isolation")
    return [original, *changed]


def capture_scan(layer, b, x, i, *, incoming=None, audit=False):
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    conv = owner.causal_conv1d_forward
    scan = owner.torch_chunk_gated_delta_rule
    rec = {}

    def observe(mod, t, cache, j, **kw):
        check(
            not rec
            and mod is op.conv1d
            and cache is None
            and j == i
            and t.shape == (64, 8192, 64)
            and mod.kernel_size == (4,)
            and mod.groups == 8192,
            "filter layout",
        )
        h = conv(mod, t, cache, j, **kw)
        if audit:
            rec["input"] = t
            rec["opts"] = kw
        rec["pre"] = t[:, :, -3:].clone()
        rec["own"] = h[:, :, -1].clone()
        if incoming is not None:
            h = merge(h, incoming)
        rec["fed"] = h[:, :, -3:].clone()
        return h

    def delta(q, k, v, *, g, beta, **kw):
        check(
            "rates" not in rec
            and kw.get("initial_state") is None
            and kw.get("use_qk_l2norm_in_kernel")
            and not kw.get("output_final_state")
            and kw.get("cu_seqlens") is None
            and q.shape == k.shape == (64, 64, 16, 128)
            and v.shape == (64, 64, 32, 128)
            and beta.shape == g.shape == (64, 64, 32),
            "scan layout",
        )
        actual = torch.cat([a[:, -3:].flatten(2) for a in (q, k, v)], 2)
        check(actual.equal(rec["fed"].transpose(1, 2)), "delivered to original scan")
        rec["rates"] = (g[:, -3:].clone(), beta[:, -3:].clone())
        return scan(q, k, v, g=g, beta=beta, **kw)

    with (
        patch.object(owner, "causal_conv1d_forward", observe),
        patch.object(owner, "torch_chunk_gated_delta_rule", delta),
    ):
        y = st.forward(layer, b, x)
    check(
        "rates" in rec
        and owner.causal_conv1d_forward is conv
        and owner.torch_chunk_gated_delta_rule is scan,
        "unhook",
    )
    return y, rec


def branch(layer, b, low, high, last, i, ref=None):
    # Only the last output is propagated. All other positions reset at each layer.
    x = low.clone()
    x[:, 63] = last
    y = x.clone()
    y[:, 61] = high[:, 61]
    v, a = capture_scan(layer, b, x, i, audit=ref is not None)
    w, d = capture_scan(layer, b, y, i, audit=ref is not None)
    check(
        a["pre"][:, :, 1:].equal(d["pre"][:, :, 1:])
        and all(
            u[:, 1:].equal(z[:, 1:])
            for u, z in zip(a["rates"], d["rates"], strict=True)
        ),
        "interaction scope",
    )
    diagnostic = None
    if ref is not None:
        check(a["input"][:, :, :61].equal(d["input"][:, :, :61]), "causal filter")
        op = layer.linear_attn
        fn = sys.modules[type(op).__module__].causal_conv1d_forward
        diagnostic = tap_audit(
            op.conv1d,
            fn,
            [a.pop("input"), d.pop("input")],
            i,
            a["opts"],
            ref,
            [a["own"], d["own"]],
        )
    # History uses the original gates at 61,62 for each background. Only final QKV changes.
    direct, r = capture_scan(layer, b, x, i, incoming=d["own"])
    history, s = capture_scan(layer, b, y, i, incoming=a["own"])
    for mixed, own, other, j, k in ((r, a, d, direct, v), (s, d, a, history, w)):
        check(
            mixed["own"].equal(own["own"])
            and mixed["fed"].equal(merge(own["fed"], other["own"]))
            and j[:, :63].equal(k[:, :63])
            and all(
                u.equal(z) for u, z in zip(mixed["rates"], own["rates"], strict=True)
            ),
            "single edge",
        )
    check(
        merge(r["fed"], s["fed"][:, :, -1]).equal(a["fed"])
        and merge(s["fed"], r["fed"][:, :, -1]).equal(d["fed"]),
        "inverse splice",
    )
    return [t[:, -1].contiguous().cpu() for t in (v, direct, history, w)], diagnostic


def advance(layer, b, x, other, t, i, native, ref):
    low_inputs = {"native": x}
    low_outputs = {"native": native}
    prev = t.pop("paths", {})
    out = {}
    for key, sites in p.ORIGINS.items():
        if i == 34:
            z = capture.old.replace(x, other, sites)
            check(capture.old.replace(z, x, sites).equal(x), "undo")
        else:
            z = torch.cat((x[:, :58], prev.pop(key).to(x.device)), 1)
        u = st.forward(layer, b, z)
        check(
            u[:, : min(sites)].equal(native[:, : min(sites)]),
            "first different position",
        )
        low_inputs[key] = z
        low_outputs[key] = u
        out[key] = (u[:, 58:] if i < 39 else u[:, -1]).contiguous().cpu()
    for bg, (lo, hi) in p.PAIRS.items():
        a, d = low_inputs[lo], low_inputs[hi]
        check(a[:, :61].equal(d[:, :61]), "same early positions")
        if i in p.LEVELS:
            count = p.width(i) // 4
            for k in range(count):
                last = a[:, 63] if i == 34 else prev.pop(p.label(bg, k)).to(x.device)
                result, diag = branch(layer, b, a, d, last, i, ref if k == 0 else None)
                if k == 0:
                    t.setdefault("taps", []).append(diag)
                for bits, y in enumerate(result):
                    out[p.label(bg, k + bits * count)] = y
        else:
            for k in range(p.width(i)):
                last = prev.pop(p.label(bg, k)).to(x.device)
                z = torch.cat((a[:, :63], last[:, None]), 1)
                v = st.forward(layer, b, z)
                out[p.label(bg, k)] = v[:, 63].contiguous().cpu()
        check(
            out[p.label(bg, 0)].equal(low_outputs[lo][:, -1].cpu()), "all-off endpoint"
        )
        if i == 34:
            check(
                out[p.label(bg, 3)].equal(low_outputs[hi][:, -1].cpu()),
                "all-on first layer",
            )
    check(not prev and len(out) == len(p.ORIGINS) + len(p.PAIRS) * p.width(i), "paths")
    t["paths"] = out


def evolve(layer, lm, head, i, pair, job, ref):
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
            advance(layer, b, x, other, t, i, native, ref)
        check(st.forward(layer, b, x).equal(native), "restored")
    if i == 39:
        score_pair(lm, head, pair, job)
        for t in pair:
            t["out"]["taps"] = t.pop("taps")


def score_pair(lm, head, pair, job):
    raw = capture.old.raw
    base = [
        raw(lm, head, t["states"]["clean"][:, -1].contiguous().cuda()) for t in pair
    ]
    ans = []
    ties = []
    for t, z in zip(pair, base, strict=True):
        ctx, n = p.ROWS[t["n"]]
        ids = capture.labels({"b": t["b"], "n": n}, job, p.Panel(ctx))
        masked = z.clone()
        masked.scatter_(1, ids[:, :1], float("-inf"))
        values, indices = masked.topk(2)
        ties.append((values[:, 0] == values[:, 1]).tolist())
        ans.append((ids, indices[:, :1]))
    check(ans[0][0].equal(ans[1][0]), "fixed candidates")
    rivals = torch.cat([v for _, v in ans], 1)
    for t, z, (ids, _), tie in zip(pair, base, ans, ties, strict=True):

        def scores(v, ids=ids):
            return torch.cat([capture.scores(v, ids), v.gather(1, rivals).float()], 1)

        out = t.pop("paths")
        check(set(out) == set(p.ARMS[1:]), "arms")
        rows = [scores(z)]
        for k in p.ARMS[1:]:
            rows.append(scores(raw(lm, head, out.pop(k).cuda())))
        t["out"] = {
            "ids": ids.tolist(),
            "rivals": rivals.tolist(),
            "rivalTies": tie,
            "scores": torch.stack(rows).tolist(),
            "nativeHash": old.pre.digest(z),
        }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-749"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-scanways-inputs.json"),
        "new inputs",
    )
    token = preflight.read(p.ROOT / "pivot-scanways-tokens.json")[job]
    reference = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buf, counts, weights = {}, [], []
    ref = None
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == token, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n, ref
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
            evolve(layer, lm, head, i, [peer, t], job, ref)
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
    result.update(spec=p.spec(), undo_layers=40, fold=counts, filters=weights)
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
