"""Measure clean answer readout with a fixed three-dimensional signal at layer 39."""

import hashlib
import json
import time
from contextlib import ExitStack

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas_gpu as a
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane as p
from experiments.cale.causal_stats import check

r = a.r


def fit(clean, induced):
    # Rows are calibration means, never test vectors. Use CPU double QR for three contrasts.
    result = []
    info = []
    for i in range(2):
        sl = slice(4 * i, 4 * i + 4)
        other = slice(4 * (1 - i), 4 * (1 - i) + 4)
        means = (
            torch.stack((clean[sl], clean[other], induced[sl, 0], induced[sl, 1]))
            .cpu()
            .double()
        )
        centered = means - means.mean(1, keepdim=True)
        q, t = torch.linalg.qr((means[:, :3] - means[:, 3:]).transpose(-1, -2))
        check((t.diagonal(dim1=-1, dim2=-2).abs() > 1e-8).all(), "rank")
        check(
            torch.allclose(
                q.transpose(-1, -2) @ q,
                torch.eye(3, dtype=q.dtype).expand(4, -1, -1),
                atol=1e-10,
            ),
            "basis",
        )
        cos = torch.linalg.svdvals(q[0].T @ q)
        template = torch.nn.functional.normalize(centered, dim=-1)
        basis = q.float().to(clean.device)
        result.append((clean[sl].mean(0), basis, template.float().to(clean.device)))
        info.append(
            {
                "basis": r.g.digest(basis),
                "templates": r.g.digest(template),
                "principal": cos.tolist(),
            }
        )
    return result, info


def match(x, target, delta):
    # Keep the same rounded target movement, including exact zero movements.
    z = x.float()
    size = (target.float() - z).norm(dim=-1)
    direction = torch.nn.functional.normalize(delta, dim=-1)
    ideal = direction * size[..., None]
    low = torch.zeros_like(size)
    high = torch.full_like(size, 2)
    best = x.expand_as(target)
    err = size
    for _ in range(20):
        scale = (low + high) * 0.5
        u = (z + ideal * scale[..., None]).to(x.dtype)
        moved = (u.float() - z).norm(dim=-1)
        d = abs(moved - size)
        best = torch.where((d < err)[..., None], u, best)
        err = torch.minimum(err, d)
        low = torch.where(moved < size, scale, low)
        high = torch.where(moved >= size, scale, high)
    actual = (best.float() - z).norm(dim=-1)
    return best, torch.stack((size, actual), -1)


def interventions(z, fitted):
    center, q, template = fitted
    x = z.float() - center
    coords = x @ q
    projected = coords @ q.transpose(-1, -2)
    # No label or donor index enters the erase arm.
    deltas = torch.stack(
        [-projected] + [projected.roll(-i, 1) - projected for i in range(1, 4)], dim=1
    )
    conditions = (z.float() + deltas).to(z.dtype)
    sizes = []
    for i in (0, 2):
        conditions[i + 1], dose = match(z, conditions[i], deltas[i + 1])
        sizes.append(dose)
    cosine = x @ template.transpose(-1, -2)
    return conditions.flatten(0, 1), torch.stack(sizes), cosine


def states(cache, z):
    w = cache["expert"] + torch.sigmoid(cache["gate"]) * z
    return cache["state"] + (w[..., None] * cache["gain"][:, None, :]).transpose(
        -1, -2
    ).flatten(-2)


def score(lm, head, cache, reference, b, fitted):
    z = cache["shared"]
    projection, dose, decoder = interventions(z, fitted)
    target = states(cache, projection)
    full = torch.stack([z.roll(-i, 0) for i in range(4)] * 4)
    full[4] = projection[0]
    full[4].copy_(z)
    history = states(cache, full)
    check(
        history[0].equal(reference) and history[4].equal(reference), "untouched readout"
    )
    all_scores = a.answer(lm, head, b, history.flatten(0, 1))
    check(all(v[:4] == v[16:20] for v in all_scores.values()), "answer restoration")
    return {
        "scores": a.answer(lm, head, b, target.flatten(0, 1)),
        "full": {k: v[:20] for k, v in all_scores.items()},
        "decoder": decoder.tolist(),
        "dose": dose.tolist(),
    }


def calibration_step(layer, trials, i, rec, values, groups):
    layer.mlp.experts.repeated = True
    for entry in trials:
        idx, b, state, shift = entry
        with ExitStack() as stack:
            if i == 39:
                cache = a.capture(layer, stack)
            h = r.layer_step(layer, b, r.expand_state(state, "cuda"), i, shift, rec, {})
        if i < 39:
            entry[2] = r.store_state(h)
        else:
            letter = groups[idx][shift][-1]
            shared = cache["shared"][:, 0].float()
            if letter in values:
                values[letter].append(shared[1:3] - shared[:1])
            entry[2] = None
    layer.mlp.experts.repeated = False


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"plane-{job}.json"
    spec = p.spec()
    check(dest.name == "pivot-378" and not path.exists(), "destination")
    check(spec == preflight.read(p.ROOT / "pivot-plane-inputs.json"), "frozen")
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(
        hashlib.sha256(idx.read_bytes()).hexdigest() == spec["index"]
        and len(lm.layers) == 40,
        "checkpoint",
    )
    index = preflight.check_index(preflight.read(idx))
    ids = p.assigned(job)
    all_rows = [row for group in p.panels() for row in group]
    groups = [all_rows[i] for i in ids]
    words = [w for row in groups for w in row]
    seq = p.prev.S.encode(tok, sorted(set(words)))
    batches = []
    for j in range(0, len(words), 64):
        batch = words[j : j + 64]
        batches.append(
            [a.initial(lm, seq, q) for q in (batch, batch[-17:] + batch[:-17])]
        )
    rec = r.prior.prior.Recorder()
    checkpoint = {}
    rows, native, trials = [], [], []
    clean, values = ({c: [] for c in p.prev.LETTERS} for _ in range(2))
    tick = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = a.Grid(st.raw_experts(source, index, i))
        if i == 34:
            rec.freeze(i, layer, source, index, checkpoint)
        if i >= 34:
            calibration_step(layer, trials, i, rec, values, groups)
        if i == 39:
            unit, _, code = a.calibrate(values)
        for number, pair in enumerate(batches):
            (b, h), (rot, shifted) = pair
            with ExitStack() as stack:
                if i == 39:
                    cache = a.capture(layer, stack)
                y = st.forward(layer, b, h)
            test = st.forward(layer, rot, shifted)
            check(y.roll(17, 0).equal(test), "native permutation")
            if i == 33 and number < 6:
                for t in range(16):
                    n = number * 16 + t
                    cb = base.batch(lm, [seq[w] for w in groups[n]] * 16)
                    del cb["initial"]
                    state = r.store_state(y[4 * t : 4 * t + 4].repeat(16, 1, 1))
                    for shift in (1, 2, 3):
                        trials.append([n, cb, state, shift])
            if i == 39:
                if number == 6:
                    means = torch.stack(
                        [torch.stack(clean[c]).mean(0) for c in p.prev.LETTERS]
                    )
                    check(all(len(v) == 32 for v in clean.values()), "fit count")
                    fitted, geometry = fit(means, unit)
                original = base.output(lm, head, y, b)
                rolled = base.output(lm, head, test, rot)
                check(
                    all(v[-17:] + v[:-17] == rolled[k] for k, v in original.items()),
                    "native scores",
                )
                native.append(original)
                for t in range(16):
                    n = number * 16 + t
                    if number < 6:
                        for j, w in enumerate(groups[n]):
                            if w[-1] in clean:
                                clean[w[-1]].append(cache["shared"][t, j].float())
                    else:
                        idx = ids[n]
                        family = ((idx - 96) % 192) // 96
                        subset = {k: v[t] for k, v in cache.items()}
                        result = score(
                            lm,
                            head,
                            subset,
                            y[4 * t : 4 * t + 4, -1],
                            b,
                            fitted[family],
                        )
                        rows.append({"item": idx, **result})
            pair[:] = [(b, y.cpu()), (rot, test.cpu())]
            del y, test
        st.release(layer)
        st.progress(i, tick)
    result = {
        "spec": spec,
        "job": job,
        "assigned": ids,
        "tokens": lab_plan.digest(seq),
        "checkpoint": checkpoint,
        "code": code,
        "geometry": geometry,
        "permutation_layers": 40,
        "native": native,
        "records": rows,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
