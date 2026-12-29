"""Position-specific interventions on a checkpoint-verified depthwise V filter."""

import sys
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pack_model, preflight
from experiments.cale import pivot_splice as p
from experiments.cale import pivot_tap_gpu as tap
from experiments.cale.causal_stats import check

r, pack = tap.r, tap.pack
ROWS = {name: [p.I[name + "." + tag] for tag in p.BACKGROUNDS] for name in p.EDITS}
TARGET = [p.I[k] for k in p.BACKGROUNDS]


def start_rows(h, e, i, study, initial):
    if i < 24:
        r.previous.boundary(h, e, i, study.key)
        return
    if i <= 31:
        h[:16] = r.g.engine.anchor.mix(h[:16], i, e)
    z = pack(h)
    if i == 24:
        check(
            z[9, :, :-3].equal(z[8, :, :-3]) and z[9, :, -2:].equal(z[8, :, -2:]),
            "sender",
        )
    if i == 31:
        for source, ids in initial:
            z[ids] = z[source].clone()
            check(z[ids].equal(z[source].expand_as(z[ids])), "seed")
    if i >= 31:
        for arm, ref in study.REPLAYS:
            check(z[study.I[arm]].equal(z[study.I[ref]]), "restored state")


def rotate(x):
    w = x.unflatten(-1, (-1, 2))
    return torch.stack((-w[..., 1], w[..., 0]), -1).flatten(-2)


def length(x):
    return x.norm(dim=-1)


def match(base, direction, target):
    """Minimize BF16 rounding error with three scalar candidates. No output scoring."""
    n = length(target)
    s = length(direction)
    scale = n / s.clamp_min(1e-22)
    error = torch.full_like(n, float("inf"))
    best = base
    for _ in range(3):
        y = (base.float() + direction * scale[..., None]).to(base.dtype)
        size = length(y.float() - base.float())
        gap = abs(size - n)
        best = torch.where((gap < error)[..., None], y, best)
        error = torch.minimum(error, gap)
        scale = scale * n / size.clamp_min(1e-22)
    realized = best.float() - base.float()
    ratio = length(realized) / n.clamp_min(1e-22)
    cos = (realized * target).sum(-1) / (length(realized) * n).clamp_min(1e-22)
    return best, torch.stack((n, s, ratio, cos), -1)


def splice(base, change, at, start):
    out = base.clone()
    out[..., start:, at] = change[..., start:, at]
    check(
        out[..., :start, :].equal(base[..., :start, :])
        and out[..., :at].equal(base[..., :at])
        and out[..., at + 1 :].equal(base[..., at + 1 :]),
        "other filter sites",
    )
    return out


def apply(op, kernels, start, y, run):
    raw = pack(run(op, y))
    zero = pack(run(kernels["lag1"], y))
    back = pack(run(kernels["restore"], y))
    check(
        back.equal(raw) and raw[:, :, :start].equal(zero[:, :, :start]),
        "filter isolation",
    )
    out = raw.clone()
    out[ROWS["global"]] = zero[ROWS["global"]]
    repair = ROWS["restore"]
    trial = splice(raw[repair], zero[repair], -2, start)
    out[repair] = splice(trial, back[repair], -2, start)
    check(out[repair].equal(raw[TARGET]), "repair failed")
    geometry = []
    for tag, base, other in (("cut", raw, zero), ("rescue", zero, raw)):
        ids = ROWS[tag]
        out[ids] = splice(base[ids], other[ids], -2, start)
        delta = other[ids, :, start:, -2].float() - base[ids, :, start:, -2].float()
        pair = []
        for k, pos in (("move", -3), ("rotate", -2)):
            j = ROWS[tag + "_" + k]
            x = base[j, :, start:, pos]
            v = (
                other[j, :, start:, pos].float() - x.float()
                if k == "move"
                else rotate(delta)
            )
            applied, stats = match(x, v, delta)
            out[j] = base[j]
            out[j, :, start:, pos] = applied
            pair.append(stats)
        geometry.append(torch.stack(pair))
    check(
        out[list(p.REF)].equal(raw[list(p.REF)])
        and out[:, :, :start].equal(raw[:, :, :start]),
        "reference",
    )
    before = length((trial.float() - raw[repair].float()).flatten(-2))
    global_change = length(
        (zero[ROWS["global"]].float() - raw[ROWS["global"]].float()).flatten(-2)
    )
    return (
        out.flatten(0, 1),
        torch.stack((before, global_change)),
        torch.stack(geometry),
    )


def receive(layer, b, h, e, i, group, audit, *, source, index, cache, intervention):
    op = layer.linear_attn
    start = 2 * op.key_dim
    check(
        i in p.LINEAR
        and op.conv_kernel_size == 4
        and op.value_dim + start == op.conv1d.groups,
        "filter site",
    )
    if i not in cache:
        cache.clear()
        name = f"model.language_model.layers.{i}.linear_attn.conv1d.weight"
        checkpoint = pack_model.tensor(source, index, name).to(op.conv1d.weight.device)
        variants, meta = tap.bank(op.conv1d, start, checkpoint)
        cache[i] = {k: variants[k] for k in ("lag0", "lag1", "restore")}
        audit.setdefault("weights", []).append(
            [i, {k: meta[k] for k in ("base", "lag0", "lag1", "restore")}]
        )
    owner = sys.modules[type(op).__module__]
    conv = owner.causal_conv1d_forward
    seen = []

    def change(module, y, *a, **kw):
        check(
            not seen and module is op.conv1d and a[0] is None and y.shape[-1] == e + 18,
            "unexpected call",
        )
        seen.append(i)

        def run(kernel, src):
            return conv(kernel, src, *a, **kw)

        result, *measures = intervention(module, cache[i], start, y, run)
        audit["reads"].append([i, *(v.cpu().tolist() for v in measures)])
        return result

    with patch.object(owner, "causal_conv1d_forward", change):
        out = r.previous.st.forward(layer, b, h)
    check(seen == [i], "missing filter")
    return out


def drive(study, initial, intervention, dest, packed, source, folder, job):
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    r.g.drive(
        dest,
        packed,
        source,
        job,
        study,
        study.key,
        r.g.schedule,
        r.send,
        partial(start_rows, study=study, initial=initial),
        reader=partial(
            receive, source=source, index=index, cache={}, intervention=intervention
        ),
    )


if __name__ == "__main__":
    drive(
        p.Study(),
        [(TARGET, rows) for rows in ROWS.values()],
        apply,
        **vars(r.g.engine.base.cli().parse_args()),
    )
