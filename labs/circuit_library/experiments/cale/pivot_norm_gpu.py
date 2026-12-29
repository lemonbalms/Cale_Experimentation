"""Measure causal write size and predict the local recurrent effect on the last query."""

import sys
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pivot_norm as p
from experiments.cale import pivot_state_gpu as s
from experiments.cale.causal_stats import check

pack, I = s.pack, p.I
GROUPS = [
    ([j for j, t in enumerate(p.ARMS) if t.startswith(k + ".")], I[ref])
    for k, ref in p.BASE.items()
]
ACTUAL = [I[t] for t in p.NAMES if t.endswith(".actual")]
RESTORE = I["native.restore"]


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def keys(k, n):
    check(n % k.shape[-2] == 0, "grouped heads")
    return unit(k).repeat_interleave(n // k.shape[-2], dim=-2)


def predict(q, k, g, beta, delta):
    """Adjoint of decay and key erasure, using only the final three positions."""
    n = delta.shape[-2]
    check(
        delta.shape[1] == 2
        and q.shape == k.shape
        and k.shape[1] == 3
        and g.shape == beta.shape == (*q.shape[:2], n),
        "reverse axes",
    )
    query = keys(q[:, -1], n) / (q.shape[-1] ** 0.5)
    key = keys(k, n)
    exact = direct = torch.zeros_like(delta[:, 0], dtype=torch.float32)
    read = query
    for i in (2, 1, 0):
        ki = key[:, i]
        b = beta[:, i].float().unsqueeze(-1)
        projection = (read * ki).sum(-1, keepdim=True) * b
        if i < 2:
            exact = exact + projection * delta[:, i].float()
            direct = (
                direct + (query * ki).sum(-1, keepdim=True) * b * delta[:, i].float()
            )
        read = (read - projection * ki) * g[:, i].float().exp().unsqueeze(-1)
    return exact, direct


def perturb(y, start):
    """Only two rows per context are needed to produce the two candidate writes."""
    z = pack(y)
    out = z.clone()
    for context, (rows, ref) in zip(p.BASE, GROUPS, strict=True):
        check(
            z[rows, :, :, :-1].equal(z[ref, :, :, :-1].expand(len(rows), -1, -1, -1)),
            "unequal prefix",
        )
        base = z[ref, :, start:, -3]
        donor = z[I["pair"], :, start:, -3] if context == "induced" else base.flip(0)
        out[I[context + ".both.actual"], :, start:, -3] = donor
        out[I[context + ".both.moved"], :, start:, -4] = (
            z[ref, :, start:, -4].float() + (donor.float() - base.float())
        ).to(z.dtype)
    check(
        out[:, :, :start].equal(z[:, :, :start])
        and out[:, :, :, :-4].equal(z[:, :, :, :-4])
        and out[:, :, :, -2:].equal(z[:, :, :, -2:]),
        "move leakage",
    )
    return out.flatten(0, 1)


def match(base, actual, moved, k, beta):
    """||beta*k*dv^T||_F is beta*||k||*||dv|| for each value head."""
    scale = (keys(k, base.shape[-2]).norm(dim=-1) * beta.float()).unsqueeze(-1)
    ref = actual.float() - base.float()
    alt = moved.float() - base.float()

    def norm(x):
        return x.flatten(-2).norm(dim=-1)

    def dot(a, b):
        return (a * b).sum(dim=(-2, -1))

    n = norm(scale * ref)
    length = norm(scale * alt)
    mul = n / length.clamp_min(1e-25)
    # A paired quarter-turn preserves the write size within each head.
    z = ref.unflatten(-1, (-1, 2))
    rotate = torch.stack((-z[..., 1], z[..., 0]), dim=-1).flatten(-2)
    rotate[..., 1::2, :] *= -1
    out = [actual]
    stats = [n, length]
    for change in (alt * mul[..., None, None], rotate):
        candidate = (base.float() + change).to(base.dtype)
        out.append(candidate)
        applied = scale * (candidate.float() - base.float())
        new = norm(applied)
        stats.extend(
            (
                new / n.clamp_min(1e-25),
                dot(applied, scale * ref) / (new * n).clamp_min(1e-25),
            )
        )
    return out, torch.stack(stats, -1)


def compose(v, k, beta, alt):
    z, key, gate, other = map(pack, (v, k, beta, alt))
    out = z.clone()
    stats = []
    segment = slice(-3, -1)
    for context, (rows, ref) in zip(p.BASE, GROUPS, strict=True):
        for tensor in (z, key, gate):
            check(
                tensor[rows, :, segment].equal(
                    tensor[ref, :, segment]
                    .unsqueeze(0)
                    .expand_as(tensor[rows, :, segment])
                ),
                "unaligned state inputs",
            )
        a = other[I[context + ".both.actual"], :, segment]
        m = other[I[context + ".both.moved"], :, segment]
        vals, geometry = match(
            z[ref, :, segment], a, m, key[ref, :, segment], gate[ref, :, segment]
        )
        stats.append(geometry)
        for dest, sites in p.DEST.items():
            for name, value in zip(p.EDITS, vals, strict=True):
                for pos in sites:
                    out[I[f"{context}.{dest}.{name}"], :, pos] = value[:, pos + 3]
    out[RESTORE, :, segment] = out[I["native.both.actual"], :, segment]
    check(
        out[list(p.p.FIXED)].equal(z[list(p.p.FIXED)])
        and out[:, :, :-3].equal(z[:, :, :-3])
        and out[:, :, -1].equal(z[:, :, -1]),
        "destination leak",
    )
    return out.flatten(0, 1), torch.stack(stats)


def forecast(q, k, g, beta, before, after, reference, measured):
    def slice_rows(a):
        return pack(a)[ACTUAL].flatten(0, 1)

    value_delta = (
        slice_rows(after)[:, -3:-1].float() - slice_rows(before)[:, -3:-1].float()
    )
    true = slice_rows(measured)[:, -1].float() - slice_rows(reference)[:, -1].float()
    pred, naive = predict(
        *(slice_rows(a)[:, -3:] for a in (q, k, g, beta)), value_delta
    )
    return torch.stack(
        [x.square().sum((-2, -1)) for x in (true, pred - true, naive - true)], -1
    ).unflatten(0, (len(ACTUAL), 2))


def run_pair(op, args, kwargs):
    owner = sys.modules[type(op).__module__]
    conv = owner.causal_conv1d_forward
    scan = owner.torch_chunk_gated_delta_rule
    start = 2 * op.key_dim
    candidates = []
    records = []

    def convolve(module, y, *a, **kw):
        check(
            module is op.conv1d and a[0] is None and y.shape[1] == start + op.value_dim,
            "convolution",
        )
        native = conv(module, y, *a, **kw)
        alt = conv(module, perturb(y, start), *a, **kw)
        check(
            native[:, :start].equal(alt[:, :start])
            and native[:, :, :-4].equal(alt[:, :, :-4]),
            "filter leakage",
        )
        candidates.append(alt[:, start:].transpose(1, 2))
        return native

    def step(q, k, v, *, g, beta, **kw):
        check(
            kw.get("use_qk_l2norm_in_kernel")
            and kw.get("initial_state") is None
            and kw.get("cu_seqlens") is None
            and not kw.get("output_final_state"),
            "chunk assumptions",
        )
        check(
            len(candidates) == len(records) + 1 and len(candidates) <= 2,
            "scan coverage",
        )
        modified, geom = compose(v, k, beta, candidates[-1].reshape_as(v))
        baseline, state = scan(q, k, v, g=g, beta=beta, **kw)
        check(state is None, "unexpected cache")
        if not records:
            measured, _ = scan(q, k, modified, g=g, beta=beta, **kw)
            error = forecast(q, k, g, beta, v, modified, baseline, measured)
            records.append((geom, error, baseline))
            return measured, None
        restored = modified.clone()
        restored[:, -3:-1] = v[:, -3:-1]
        check(restored.equal(v) and geom.equal(records[0][0]), "write recovery")
        repaired, _ = scan(q, k, restored, g=g, beta=beta, **kw)
        check(
            baseline.equal(repaired) and repaired.equal(records[0][2]), "scan recovery"
        )
        records.append(None)
        return repaired, None

    with (
        patch.object(owner, "causal_conv1d_forward", convolve),
        patch.object(owner, "torch_chunk_gated_delta_rule", step),
    ):
        changed = pack(s.c.first(op.forward(*args, **kwargs)))
        undone = pack(s.c.first(op.forward(*args, **kwargs)))
    check(len(records) == 2, "missing scan")
    return changed, undone, *records[0][:2]


def receive(layer, b, h, e, i, group, audit):
    check(
        i in p.p.LINEAR
        and layer.layer_type == "linear_attention"
        and b["x"].shape[1] == e + 18,
        "receiver",
    )
    calls = []

    def hook(op, args, kwargs, result):
        check(
            not calls and kwargs.get("cache") is None and op.conv_kernel_size == 4,
            "unexpected invocation",
        )
        calls.append(i)
        raw = pack(s.c.first(result))
        changed, undone, geometry, error = run_pair(op, args, kwargs)
        check(
            raw.equal(undone) and raw[list(p.p.FIXED)].equal(changed[list(p.p.FIXED)]),
            "module recovery",
        )
        if i == 32:
            check(
                changed[RESTORE].equal(changed[I["native.both.actual"]]),
                "initial perturbation",
            )
        rows = ACTUAL + [RESTORE]
        damage = (changed[rows, :, -1].float() - undone[rows, :, -1].float()).norm(
            dim=-1
        )
        audit["reads"].append(
            [i, damage.cpu().tolist(), geometry.cpu().tolist(), error.cpu().tolist()]
        )
        out = raw.clone()
        out[s.VARIABLE, :, -1] = changed[s.VARIABLE, :, -1]
        out[RESTORE, :, -1] = undone[RESTORE, :, -1]
        check(
            out[:, :, :-1].equal(raw[:, :, :-1])
            and out[RESTORE].equal(out[I["clean"]]),
            "trajectory repair",
        )
        return (
            (out.flatten(0, 1), *result[1:])
            if isinstance(result, tuple)
            else out.flatten(0, 1)
        )

    handle = layer.linear_attn.register_forward_hook(hook, with_kwargs=True)
    try:
        out = s.r.previous.st.forward(layer, b, h)
        check(calls == [i], "missing read")
        return out
    finally:
        handle.remove()


def run(dest, packed, source, folder, job):
    study = p.Study()
    s.r.g.drive(
        dest,
        packed,
        source,
        job,
        study,
        study.key,
        s.r.g.schedule,
        s.r.send,
        partial(s.boundary, groups=GROUPS),
        reader=receive,
    )


if __name__ == "__main__":
    run(**vars(s.r.g.engine.base.cli().parse_args()))
