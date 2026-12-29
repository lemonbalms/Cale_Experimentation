"""Intervene at the layer 34 state write, gated read and physical output matrix."""

import sys
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from experiments.cale import pivot_axis_gpu as a
from experiments.cale import pivot_conduit as p
from experiments.cale import pivot_locus_gpu as control
from experiments.cale import pivot_norm_gpu as recurrence
from experiments.cale.causal_stats import check

norm = a.edge.length
pack = a.pack
digest = a.edge.tap.digest


def heads(x):
    return x.unflatten(-1, (p.HEADS, p.WIDTH))


def shares(value, state, post, weight):
    """One unedited history per calibration row, never validation activations."""
    parts = torch.einsum("ohd,bhd->bho", heads(weight.float()), post.float())
    x = torch.stack([t.float().square().sum(-1) for t in (value, state, parts)], 1)
    check(x.shape == (64, 3, 32), "head views")
    last = pack(x)[:, :, 1]
    check((last.sum(-1) > 0).all(), "calibration zero")
    return (last / last.sum(-1, keepdim=True)).double().mean((0, 1)).tolist()


def mask(ids, device):
    z = torch.zeros(p.HEADS, device=device, dtype=torch.bool)
    z[ids] = True
    check(z.sum() == p.TAKE, "selection count")
    return z


def variants(weight, checkpoint, ids):
    check(
        weight.dtype == checkpoint.dtype == torch.bfloat16
        and weight.equal(checkpoint)
        and weight.shape == (2048, 4096),
        "projection source",
    )
    z = heads(weight)
    out = {}
    for k in ("off", "other", "plus", "minus"):
        w = z.clone()
        selected = mask(ids["other" if k == "other" else "out"], z.device)
        if k in ("plus", "minus"):
            part = z[:, selected]
            sign = 1 if k == "plus" else -1
            w[::2, selected] = -sign * part[1::2]
            w[1::2, selected] = sign * part[::2]
            check(
                w[:, selected]
                .square()
                .equal(part.reshape(1024, 2, 4, 128).flip(1).reshape_as(part).square()),
                "rotation",
            )
        else:
            w[:, selected] = 0
        check(
            w[:, ~selected].equal(z[:, ~selected]) and not w.equal(z), "offsite columns"
        )
        out[k] = w.flatten(1)
    restored = heads(out["off"].clone())
    restored[:, ids["out"]] = heads(checkpoint)[:, ids["out"]]
    out["back"] = restored.flatten(1)
    check(out["back"].equal(weight), "column restoration")
    return out


def scan_ok(kw):
    check(
        kw.get("use_qk_l2norm_in_kernel")
        and kw.get("initial_state") is None
        and kw.get("cu_seqlens") is None
        and not kw.get("output_final_state"),
        "scan contract",
    )


class Recorder:
    def __init__(self):
        self.energy = []

    @contextmanager
    def observe(self, i, layer, bank):
        if i != 34:
            yield
            return
        op = layer.linear_attn
        owner = sys.modules[type(op).__module__]
        scan = owner.torch_chunk_gated_delta_rule
        cache = {}

        def compare(q, k, v, *, g, beta, **kw):
            scan_ok(kw)
            check(not cache and len(bank) == len(self.energy) + 1, "calibration order")
            raw, state = scan(q, k, v, g=g, beta=beta, **kw)
            x = pack(v)[:, :, :, -2].flatten(-2)
            delta = (bank[-1].flip(0) - bank[-1])[None, :, None, :].expand_as(x)
            changed = a.edge.match(x, delta, delta)[0]
            alt = v.clone()
            alt[:, -2] = heads(changed.flatten(0, 2))
            modified, _ = scan(q, k, alt, g=g, beta=beta, **kw)
            check(
                state is None and raw[:, :-2].equal(modified[:, :-2]),
                "calibration drift",
            )
            cache.update(
                raw=raw[:, -1],
                other=modified[:, -1],
                dv=alt[:, -2].float() - v[:, -2].float(),
            )
            return raw, state

        def capture(module, inputs, out):
            raw, gate = inputs

            def last(x):
                return x.reshape(64, -1, p.HEADS, p.WIDTH)[:, -1]

            check(last(raw).equal(cache["raw"]), "calibration norm input")
            z = last(gate).reshape(-1, p.WIDTH)
            changed = module.forward(cache["other"].reshape_as(z), z).reshape_as(
                cache["other"]
            )
            self.energy.append(
                shares(
                    cache["dv"],
                    cache["other"].float() - cache["raw"].float(),
                    changed.float() - last(out).float(),
                    op.out_proj.weight,
                )
            )

        with (
            patch.object(owner, "torch_chunk_gated_delta_rule", compare),
            op.norm.register_forward_hook(capture),
        ):
            yield

    def freeze(self, i, layer, source, index, entry):
        if i != 34:
            return
        self.ids = p.selected(self.energy)
        w = layer.linear_attn.out_proj.weight.detach()
        stored = a.edge.pack_model.tensor(source, index, p.KEY).to(w.device)
        self.weights = variants(w, stored, self.ids)
        entry["selection"] = {
            "energies": self.energy,
            "heads": self.ids,
            "columns": {k: digest(x) for k, x in {"source": w, **self.weights}.items()},
        }


def treatment(study, name, i):
    if name in ("clean", "undo", "native.off", "native.other"):
        return False
    if i != 34:
        return True
    if study.key == "columns":
        return name.split(".")[-1] == "open"
    return name not in ("rest", "post.keep", "post.all")


def write(kernel, kernels, start, y, run, *, study, basis, group, layer, rec):
    raw = pack(run(kernel, y))
    out = raw.clone()
    x = raw[:, :, :, start:, -2]
    v = out[:, :, :, start:, -2]
    d, _, m = (u[group] for u in basis)
    delta = (m.flip(0) - m)[:, None]
    goal = (delta[..., None] * d).expand_as(x[0])
    rows = [i for i, k in enumerate(study.ARMS) if treatment(study, k, layer)]
    idx = rows + [15]
    full = goal.expand_as(x[idx])
    v[idx] = a.edge.match(x[idx], full, full)[0]
    check(not v[15].equal(x[15]), "undo dose")
    v[15] = pack(run(kernels["restore"], y))[15, :, :, start:, -2]
    if layer == 34 and study.key == "conduit":
        check(x[1:15].equal(x[1:2].expand_as(x[1:15])), "baseline drift")
        for key in p.SITES:
            sel = mask(rec.ids[key], x.device)[:, None]
            for suffix, subset in (("keep", sel), ("drop", ~sel)):
                j = study.I[key + "." + suffix]
                v[j] = torch.where(subset, heads(v[2]), heads(v[1])).flatten(-2)
    check(
        out[0].equal(raw[0])
        and out[-1].equal(raw[0])
        and out[..., :start, :].equal(raw[..., :start, :])
        and out[..., :-2].equal(raw[..., :-2])
        and out[..., -1].equal(raw[..., -1]),
        "offsite write",
    )
    diff = v.float() - x.float()
    return out.flatten(0, 2), torch.stack(
        [norm(diff), norm(x.float()), a.dot(diff, d) * delta.sign()], -1
    )


def formula(q, k, g, beta, delta, observed):
    """Direct read, written decay and the subtraction induced by the final key."""
    n = delta.shape[-2]
    key = recurrence.keys(k, n)
    query = recurrence.keys(q[:, -1], n) / q.shape[-1] ** 0.5
    direct = a.dot(query, key[:, -2]) * beta[:, -2].float()
    correction = (
        a.dot(query, key[:, -1])
        * a.dot(key[:, -1], key[:, -2])
        * beta[:, -1].float()
        * beta[:, -2].float()
    )
    decay = g[:, -1].float().exp()
    naive = direct[..., None] * delta
    timed = naive * decay[..., None]
    pred = ((direct - correction) * decay)[..., None] * delta

    def energy(t):
        return t.square().sum((-1, -2))

    return torch.stack(
        [
            energy(observed),
            energy(pred),
            energy(observed - pred),
            energy(observed - timed),
            energy(observed - naive),
            (observed * pred).sum((-1, -2)),
        ],
        -1,
    )


def projections(study, x, sel):
    """Patch just the final gated activations. The complementary masks must reassemble."""
    I = study.I
    out = pack(x).clone()
    z = heads(out[:, :, :, -1])
    rest, full = z[1].clone(), z[2].clone()
    for name in p.SITES:
        active = mask(sel[name], x.device)[:, None]
        for suffix, sub in (("keep", active), ("drop", ~active)):
            expected = torch.where(sub, full, rest)
            check(z[I[name + "." + suffix]].equal(expected), "head independence")
            if name == "out":
                z[I["post." + suffix]] = expected
    z[I["post.all"]] = full
    repair = z[I["repair"]]
    repair.copy_(z[I["post.drop"]])
    damaged = (repair.float() - full.float()).flatten(-2).norm(dim=-1)
    repair[:, :, sel["out"]] = full[:, :, sel["out"]]
    check(
        repair.equal(full) and out[:, :, :, :-1].equal(pack(x)[:, :, :, :-1]),
        "post repair",
    )
    return out.flatten(0, 2), damaged


def oriented(study, y, row):
    I = study.I
    z = pack(y).clone()
    base = z[1, :, :, -1]
    change = z[I["out.keep"], :, :, -1].float() - base.float()
    direction = a.edge.rotate(change)
    unit = change / norm(change).clamp_min(1e-20)[..., None]
    fixed, first, last = control.matched(
        base.expand(2, *base.shape),
        torch.stack([direction, -direction]),
        change.expand(2, *change.shape),
        unit,
    )
    z[[I["turn"], I["reverse"]], :, :, -1] = fixed
    row["controls"] = [first.tolist(), last.tolist()]
    return z.flatten(0, 2)


def physical(study, x, y, rec, row):
    z = pack(y).clone()
    for k, w in rec.weights.items():
        v = pack(linear(x, w))
        if k == "back":
            check(v.equal(pack(y)), "full matrix replay")
        ix = [study.I[k + "." + ref] for ref in ("rest", "open")]
        if k in ("off", "other"):
            ix.append(study.I["native." + k])
        z[ix, :, :, -1] = v[ix, :, :, -1]
    row["damage"] = norm(z[:, :, :, -1].float() - pack(y)[:, :, :, -1].float()).tolist()
    return z.flatten(0, 2)


@contextmanager
def monitor(study, op, rec, row):
    owner = sys.modules[type(op).__module__]
    scan = owner.torch_chunk_gated_delta_rule
    end = 15 if study.key == "conduit" else 13

    def shared(x):
        z = pack(x)
        check(
            z[1:end].equal(z[1:2].expand_as(z[1:end])), "different companion histories"
        )

    def track(q, k, v, *, g, beta, **kw):
        scan_ok(kw)
        for x in (q, k, g, beta, v[:, :-2], v[:, -1]):
            shared(x)
        raw, state = scan(q, k, v, g=g, beta=beta, **kw)
        check(state is None and "formula" not in row, "unexpected state")

        def difference(x):
            z = pack(x)
            return z[2].float() - z[1].float()

        def flat(x):
            return pack(x)[1].flatten(0, 1)

        dv = difference(v[:, -2])
        state_delta = difference(raw[:, -1])
        row["formula"] = (
            formula(
                *(flat(x) for x in (q, k, g, beta)),
                dv.flatten(0, 1),
                state_delta.flatten(0, 1),
            )
            .unflatten(0, (2, 2))
            .tolist()
        )
        row["path"] = [t.float().square().sum(-1).tolist() for t in (dv, state_delta)]
        return raw, state

    def check_gate(module, inputs, out):
        shared(inputs[1].reshape(64, -1, p.HEADS, p.WIDTH)[:, -1])

    def before(module, inputs):
        x = inputs[0]
        z = pack(x)[:, :, :, -1]
        step = heads(z[2].float() - z[1].float())
        projected = torch.einsum("ohd,ijhd->ijho", heads(module.weight.float()), step)
        row["path"].append(projected.square().sum(-1).tolist())
        if study.key == "conduit":
            edited, damage = projections(study, x, rec.ids)
            row["damage"] = damage.tolist()
            return (edited,)

    def after(module, inputs, out):
        y = (
            oriented(study, out, row)
            if study.key == "conduit"
            else physical(study, inputs[0], out, rec, row)
        )
        check(y[:, :-1].equal(out[:, :-1]), "offsite projection")
        for k, ref in p.REPLAY[study.key]:
            check(
                pack(y)[study.I[k], :, :, -1].equal(pack(y)[study.I[ref], :, :, -1]),
                "projection endpoint",
            )
        return y

    with (
        patch.object(owner, "torch_chunk_gated_delta_rule", track),
        op.norm.register_forward_hook(check_gate),
        op.out_proj.register_forward_pre_hook(before),
        op.out_proj.register_forward_hook(after),
    ):
        yield
    check("damage" in row and len(row["path"]) == 3, "hooks")


def clamp(study, y):
    z = pack(y)
    out = z.clone()
    for i, k in enumerate(study.ARMS):
        base = 1 if treatment(study, k, 32) else 0
        check(z[i, :, :, :-2].equal(z[base, :, :, :-2]), "prefix drift")
        out[i, :, :, -2] = z[base, :, :, -2]
    check(out[:, :, :, -1].equal(z[:, :, :, -1]), "last row")
    return out.flatten(0, 2)


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis, *, rec):
    if i in p.LAYERS:
        intervene = partial(
            write, study=study, basis=basis, group=group, layer=i, rec=rec
        )
        run = partial(receive, layer, b, h, at, i, None, row, intervention=intervene)
        if i == 34:
            with monitor(study, layer.linear_attn, rec, row):
                nxt = clamp(study, run())
        else:
            nxt = run()
    else:
        nxt = a.st.forward(layer, b, h)
    z = pack(nxt)
    for k, ref in p.REPLAY[study.key]:
        check(z[study.I[k]].equal(z[study.I[ref]]), "downstream replay")
    if i >= 34:
        for j, k in enumerate(study.ARMS):
            base = 1 if treatment(study, k, 32) else 0
            check(z[j, :, :, :-1].equal(z[base, :, :, :-1]), "unclamped history")
    return nxt


if __name__ == "__main__":
    args = vars(a.base.cli().parse_args())
    key = {"pivot-" + groups[0]: key for key, groups in p.GROUPS.items()}[
        args["dest"].name
    ]
    rec = Recorder()
    a.run(
        **args, study=p.Study(key), key=key, step=partial(step, rec=rec), recorder=rec
    )
