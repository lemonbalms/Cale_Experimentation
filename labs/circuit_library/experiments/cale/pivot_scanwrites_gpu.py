"""Send individual state updates into the model's own chunked delta rule."""

import json
import sys
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_scanways_gpu as refgpu
from experiments.cale import pivot_scanwrites as p
from experiments.cale.causal_stats import check

old, st, port, capture = refgpu.old, refgpu.st, refgpu.port, refgpu.capture


def rotate(a, b):
    # Rotate the actual update at each head, before conversion to the scan dtype.
    delta = b.double() - a.double()
    z = delta.reshape(*delta.shape[:-1], -1, 2)
    r = torch.stack((-z[..., 1], z[..., 0]), -1).reshape_as(delta)
    check(
        torch.equal(z.square().sum(-1), r.reshape_as(z).square().sum(-1))
        and not ((z * r.reshape_as(z)).sum(-1) != 0).any(),
        "length and orientation",
    )
    y = (a.double() + r).to(a.dtype)
    return y, torch.stack(
        (delta.square().sum(), (y.double() - a.double()).square().sum())
    )


def gather(fields):
    return tuple(fields[k][:, site].clone() for site, k in p.FIELDS)


def set_rows(fields, incoming, mask):
    out = fields.copy()
    for j, (site, key) in enumerate(p.FIELDS):
        if mask & (1 << j):
            if out[key] is fields[key]:
                out[key] = fields[key].clone()
            out[key][:, site] = incoming[j]
    return out


def forward(layer, b, x, *, record=None, base=None, donor=None, mask=0, undo=False):
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    original = owner.torch_chunk_gated_delta_rule
    count = 0

    def delta(q, k, v, *, g, beta, **kwargs):
        nonlocal count
        count += 1
        fields = {"k": k, "v": v, "g": g, "beta": beta}
        if record is not None:
            check(
                kwargs.get("initial_state") is None
                and kwargs.get("use_qk_l2norm_in_kernel")
                and not kwargs.get("output_final_state")
                and kwargs.get("cu_seqlens") is None
                and k.shape == q.shape == (64, 64, 16, 128)
                and v.shape == (64, 64, 32, 128)
                and beta.shape == g.shape == (64, 64, 32),
                "scan layout",
            )
            record["fields"] = gather(fields)
            record["rates"] = torch.stack([g[:, 62:], beta[:, 62:]])
        elif mask:
            inp = set_rows(fields, donor, abs(mask))
            if undo:
                inp = set_rows(inp, base, abs(mask))
                check(
                    all(fields[m].equal(inp[m]) for m in fields), "restore every field"
                )
            fields = inp
        return original(
            q, fields["k"], fields["v"], g=fields["g"], beta=fields["beta"], **kwargs
        )

    with patch.object(owner, "torch_chunk_gated_delta_rule", delta):
        result = st.forward(layer, b, x)
    check(count == 1 and owner.torch_chunk_gated_delta_rule is original, "one scan")
    return result


def prepare(layer, b, a, d, last, i):
    # Earlier rows cannot see position 63. Hold the same incoming last state for both captures.
    x = a.clone()
    x[:, -1] = last
    z = x.clone()
    z[:, 61] = d[:, 61]
    low, high = {}, {}
    owner = sys.modules[type(layer.linear_attn).__module__]
    conv = owner.causal_conv1d_forward

    def capture_conv(mod, t, cache, j, **kw):
        check(cache is None and mod is layer.linear_attn.conv1d and j == i, "conv")
        u = conv(mod, t, None, j, **kw)
        low["own"] = u[:, :, -1].clone()
        return u

    with patch.object(owner, "causal_conv1d_forward", capture_conv):
        clean = forward(layer, b, x, record=low)
    check(owner.causal_conv1d_forward is conv, "conv restore")
    forward(layer, b, z, record=high)
    check(low["rates"].equal(high["rates"]), "unchanged rates")
    lo, hi = low["fields"], high["fields"]
    expected, _ = refgpu.capture_scan(layer, b, z, i, incoming=low["own"])
    undo = forward(layer, b, x, base=lo, donor=hi, mask=63, undo=True)
    check(undo.equal(clean), "full output restored")
    rot = list(hi)
    stats = []
    for j in (0, 1, 4, 5):
        rot[j], s = rotate(lo[j], hi[j])
        stats.append(s)
    return hi, rot, expected[:, -1].clone(), torch.stack(stats).tolist()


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
        if i < 36:
            continue
        if i == 36:
            candidates = [(k, k) for k in p.PREFIX]
            lasts = {k: a[:, -1] for k in p.PREFIX}
        elif i == 38:
            candidates = p.ROUTES
            lasts = {k: prev.pop(p.label(bg, (k, k))).cuda() for k in p.PREFIX}
        else:
            candidates = [(k, k) for k in p.PREFIX] if i == 37 else p.ROUTES
        if i in p.LEVELS:
            changes, rot, expected, stats = prepare(layer, b, a, d, lasts[63], i)
            t.setdefault("norms", []).append(stats)
        for route in candidates:
            name = p.label(bg, route)
            z = a.clone()
            if i in p.LEVELS:
                z[:, -1] = lasts[route[0]]
                k = route[1]
                u = forward(layer, b, z, donor=rot if k < 0 else changes, mask=k)
                if route == (63, 63):
                    check(u[:, -1].equal(expected), "history replay")
            else:
                z[:, -1] = prev.pop(name).cuda()
                u = st.forward(layer, b, z)
            out[name] = u[:, -1].contiguous().cpu()
        check(
            out[p.label(bg, (0, 0))].equal(low_outputs[lo][:, -1].cpu()), "low output"
        )
    check(not prev, "route state")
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
            t["out"]["norms"] = t.pop("norms")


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
        dest.name == "pivot-761"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-scanwrites-inputs.json"),
        "new inputs",
    )
    token = preflight.read(p.ROOT / "pivot-scanwrites-tokens.json")[job]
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
