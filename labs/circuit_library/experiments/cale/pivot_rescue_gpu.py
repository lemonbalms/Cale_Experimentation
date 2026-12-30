"""Same-batch controls, six shared-vector omissions and exact restoration."""

import hashlib
import json
import time
from contextlib import ExitStack

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_carry_gpu as prior
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_rescue as p
from experiments.cale.causal_stats import check

g, pack = prior.g, prior.pack
TARGET = [1, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14]
CONTROL = [2, 4, 13]


def match(original, edit, control):
    x = original.float()
    delta = control.float() - x
    target = g.norm(edit.float() - x)
    source = g.norm(delta)
    check((target > 0).all() and (source > 0).all(), "zero dose")
    scale = (target / source)[:, None]
    # Match the actual post-projection displacement, including BF16 rounding.
    # Keep the closest candidate on the original ray. No scores enter here.
    best = control
    err = (source - target).abs()
    for _ in range(5):
        trial = (x + delta * scale).to(original.dtype)
        size = g.norm(trial.float() - x)
        diff = (size - target).abs()
        best = torch.where((diff < err)[:, None], trial, best)
        err = torch.minimum(err, diff)
        scale = scale * (target / size.clamp_min(1e-12))[:, None]
    measured = g.norm(best.float() - x)
    check(((measured - target).abs() <= 0.03 * target).all(), "control dose")
    return best, torch.stack((target, source, measured), -1)


def project(args, shift):
    src = pack(args[0])
    check(
        src.dtype == torch.bfloat16 and src.equal(src[:1].expand_as(src)),
        "shared history",
    )
    out = src.clone()
    z = g.heads(out[:, :, -1])
    for slots, key in ((TARGET, "target"), (CONTROL, "control")):
        ids = p.PAIRS[key]
        x = z[0, :, ids, :].float()
        value = ((x + x.roll(-shift, 0)) * 0.5).bfloat16()
        for i in slots:
            z[i, :, ids, :] = value
        keep = [i for i in range(32) if i not in ids]
        check(
            z[slots][:, :, keep].equal(z[:1, :, keep].expand(len(slots), -1, -1, -1)),
            "head scope",
        )
    z[15] = z[1]
    z[15] = z[0]
    check(
        out[0].equal(src[0])
        and out[15].equal(src[0])
        and out[:, :, :-1].equal(src[:, :, :-1]),
        "undo",
    )
    return (out.flatten(0, 1),)


def restore(args, out, rec, row):
    x = pack(out).clone()
    z = x[:, :, -1]
    w = g.heads(rec.weights["off"].clone())
    ids = p.PAIRS["target"]
    check(not w[:, ids].any(), "checkpoint cut")
    w[:, ids] = g.heads(rec.weights["back"])[:, ids]
    check(w.flatten(1).equal(rec.weights["back"]), "checkpoint restoration")
    replay = pack(g.linear(args[0], w.flatten(1)))
    check(replay.equal(x), "checkpoint projection")
    z[14] = replay[14, :, -1]
    check(
        z[TARGET].equal(z[1].expand(len(TARGET), -1, -1))
        and z[CONTROL].equal(z[2].expand(len(CONTROL), -1, -1))
        and z[0].equal(z[15]),
        "projection roles",
    )
    matched, dose = match(z[0], z[1], z[2])
    z[CONTROL] = matched.unsqueeze(0).expand(len(CONTROL), -1, -1)
    row["dose"] = dose.tolist()
    prior.prior.stamp(z, row, [0, 1, 2, 14, 15])
    return x.flatten(0, 1)


def clamp_shared(x, i):
    z = x.unflatten(0, (16, 4, -1))
    out = z.clone()
    live = z[:, :, -1]
    # Reinsert the original live output for arm 14 after a local clamp.
    out[[5, i - 34 + 6, 14], :, -1] = live[:1].expand(3, -1, -1)
    out[14, :, -1] = live[14]
    check(
        out[14].equal(z[1])
        and out[5, :, -1].equal(live[0])
        and out[i - 34 + 6, :, -1].equal(live[0])
        and out[:, :, :-1].equal(z[:, :, :-1]),
        "shared intervention",
    )
    return out.flatten(0, 2), g.norm(
        live[[1, 2, i - 34 + 6]].float() - live[:1].float()
    )


def layer_step(layer, b, h, i, shift, rec, row):
    cache = {}

    def gain(_, args, out):
        check(out[1][:, -1].equal(h[:, -1]), "attention operand")
        cache["gain"] = out[2]

    def attention(_, args, out):
        v = out[0] if isinstance(out, tuple) else out
        cache["a"] = prior.write(v, cache["gain"])

    def before(_, args):
        x = args[0]
        a = cache["a"]
        check((h[:, -1] + a).equal(x[:, -1]), "attention sum")
        if i == 34:
            cache["state"] = x[:, -1].clone()
            return None
        y = pack(a)
        changed = y[:1].expand_as(y).clone()
        changed[12:14] = y[12:14]
        cache["state"] = h[:, -1] + changed.flatten(0, 1)
        u = x.clone()
        u[:, -1] = cache["state"]
        check(pack(u)[12:14].equal(pack(x)[12:14]), "free attention")
        return (u,)

    def mix(_, args, out):
        check(out[1][:, -1].equal(cache["state"]), "MLP residual")
        cache["mg"] = out[2]

    def shared(_, args, out):
        val, delta = clamp_shared(out, i)
        cache["change"] = delta
        cache["vector"] = val.view(64, -1, val.shape[-1])[:, -1]
        return val

    def record(key):
        def receive(_, args, out):
            cache[key] = out.view(64, -1, out.shape[-1])[:, -1]

        return receive

    def post(_, args, out):
        check(
            (cache["expert"] + torch.sigmoid(cache["gate"]) * cache["vector"]).equal(
                out[:, -1]
            ),
            "combination",
        )
        cache["m"] = prior.write(out, cache["mg"])

    att = (
        layer.self_attn
        if layer.layer_type == "indexed_attention"
        else layer.linear_attn
    )
    with ExitStack() as stack:
        if i == 34:
            op = layer.linear_attn.out_proj
            stack.enter_context(
                op.register_forward_pre_hook(lambda _, args: project(args, shift))
            )
            stack.enter_context(
                op.register_forward_hook(
                    lambda _, args, out: restore(args, out, rec, row)
                )
            )
        for module, callback in (
            (layer.attn_hyper_connection, gain),
            (att, attention),
            (layer.mlp_hyper_connection, mix),
            (layer.mlp.shared_expert, shared),
            (layer.mlp.shared_expert_gate, record("gate")),
            (layer.mlp.experts, record("expert")),
            (layer.mlp, post),
        ):
            stack.enter_context(module.register_forward_hook(callback))
        stack.enter_context(
            layer.mlp_hyper_connection.register_forward_pre_hook(before)
        )
        raw = st.forward(layer, b, h)
    check((cache["state"] + cache["m"]).equal(raw[:, -1]), "MLP sum")
    w = pack(cache["m"]).clone()
    w[3:5] = w[:1].clone().expand(2, -1, -1)
    y = pack(raw).clone()
    y[:, :, -1] = pack(cache["state"]) + w
    check(
        y[0].equal(y[15])
        and y[1].equal(y[14])
        and y[:, :, :-1].equal(y[:1, :, :-1].expand_as(y[:, :, :-1]))
        and y[12:14].equal(pack(raw)[12:14]),
        "state restoration",
    )
    # Before an omission the unperturbed path and its future replicas agree.
    check(
        all(y[j - 34 + 6].equal(y[1]) for j in p.LAYERS if j > i), "premature removal"
    )
    row.setdefault("shared", []).append([i, cache["change"].tolist()])
    return y.flatten(0, 1)


def store_state(x):
    # Within a trial only the last token differs across the sixteen conditions.
    y = pack(x)
    check(
        y[:, :, :-1].equal(y[:1, :, :-1].expand_as(y[:, :, :-1])),
        "non-identical prefix",
    )
    return y[0, :, :-1].contiguous().cpu(), x[:, -1].contiguous().cpu()


def expand_state(state, device):
    stem, last = state
    y = stem.to(device)
    x = torch.empty((64, y.shape[1] + 1, y.shape[-1]), dtype=y.dtype, device=device)
    pack(x)[:, :, :-1] = y.unsqueeze(0).expand(16, -1, -1, -1)
    x[:, -1] = last.to(device)
    return x


def verify_scores(result):
    for a in result.values():
        check(a[:4] == a[-4:] and a[4:8] == a[56:60], "score restoration")


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    key = {"pivot-" + v[0]: k for k, v in p.GROUPS.items()}[dest.name]
    path = dest / f"rescue-{job}.json"
    check(not path.exists(), "existing results")
    summary = p.references()
    meta = p.manifest(key, summary)
    words = [
        w for group in p.groups(key, summary) for quartet in group for w in quartet
    ]
    assigned = list(range(job, len(words) // 64, 3))
    shifts = [1] if key == "paired" else [1, 2, 3]
    lm, head, tok = base.load(packed)
    check(len(lm.layers) == 40, "model")
    seq = p.screen.encode(tok, words)
    idx = source / "model.safetensors.index.json"
    check(
        hashlib.sha256(idx.read_bytes()).hexdigest() == meta["index"],
        "checkpoint index",
    )
    index = preflight.check_index(preflight.read(idx))
    batches = [
        base.batch(lm, [seq[w] for w in words[k * 64 : k * 64 + 64]]) for k in assigned
    ]
    states = [b.pop("initial").cpu() for b in batches]
    rec = prior.prior.Recorder()
    trials = []
    natural = []
    checkpoint = {}
    t = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        if i == 34:
            rec.freeze(i, layer, source, index, checkpoint)
        for k, b in enumerate(batches):
            nxt = st.forward(layer, b, states[k])
            if i == 39:
                natural.append(base.output(lm, head, nxt, b))
            states[k] = nxt.cpu()
            del nxt
        if i == 33:
            for n, (b, h) in enumerate(zip(batches, states, strict=True)):
                for j in range(16):
                    sl = slice(j * 4, j * 4 + 4)
                    ids = b["x"][sl].cpu().tolist() * 16
                    initial = store_state(h[sl].repeat(16, 1, 1))
                    for shift in shifts:
                        trials.append(
                            [
                                ids,
                                initial,
                                {"item": assigned[n] * 16 + j, "shift": shift},
                            ]
                        )
        if i >= 34:
            for item in trials:
                ids, state, row = item
                # Recompute rotary positions with the same 64 rows on every call.
                trial = base.batch(lm, ids)
                del trial["initial"]
                x = expand_state(state, trial["x"].device)
                y = layer_step(layer, trial, x, i, row["shift"], rec, row)
                if i == 39:
                    row["scores"] = base.output(lm, head, y, trial)
                    verify_scores(row["scores"])
                item[1] = store_state(y)
                del trial, x, y
            print(
                "trial layer",
                i,
                len(trials),
                round(time.monotonic() - t, 2),
                flush=True,
            )
        st.release(layer)
        st.progress(i, t)
    check(
        len(trials) == len(assigned) * 16 * len(shifts)
        and len(natural) == len(assigned),
        "coverage",
    )
    out = {
        "job": job,
        "meta": meta,
        "checkpoint": checkpoint,
        "batches": assigned,
        "natural": natural,
        "records": [r for _, _, r in trials],
    }
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
