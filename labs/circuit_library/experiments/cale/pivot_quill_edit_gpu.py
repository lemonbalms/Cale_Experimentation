"""Weight-only replays of the shared down projection. Never mutate the checkpoint."""

import json
import time

import torch
from safetensors.torch import load_file
from torch.nn.functional import linear

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_quill_edit as plan
from experiments.cale import pivot_quill_gpu as collect
from experiments.cale.causal_stats import check

p = plan.p
digest = collect.rank.digest


def fit(x, z, w):
    # x and z contain only the four calibration means for one family.
    x, z, w = (v.cpu().double() for v in (x, z, w))
    xf = x - x.mean(0)
    zf = z - z.mean(0)
    q, r = torch.linalg.qr((z[:3] - z[3]).T)
    check((r.diag().abs() > 1e-8).all(), "calibration rank")
    contributions = (xf * (zf @ w)).sum(0)
    norms = w.norm(dim=0)
    scores = contributions.tolist()
    ids, pairs = plan.choose(scores, norms.tolist())
    # This is the signed contribution to the centered inner product. In BF16
    # the rounded training means need not exactly equal the FP64 linear map.
    predicted = xf @ w.T
    check(torch.allclose(contributions.sum(), (predicted * zf).sum()), "conservation")
    return {
        "q": q,
        "center": z.mean(0),
        "ids": ids,
        "matched": pairs,
        "summary": {
            "basis": digest(q),
            "center": digest(z.mean(0)),
            "ids": ids,
            "matched": pairs,
            "scores": scores,
            "energy": float(zf.square().sum()),
            "signed": float(contributions.sum()),
            "rounding": float((predicted - zf).norm() / zf.norm()),
        },
    }


def weight_bank(raw, here, away):
    # Orthogonally remove the output directions in high precision; evaluate
    # the edited copies through the original BF16 operation.
    w = raw.cpu().double()

    def cut(b):
        q = b["q"]
        return q @ (q.T @ w)

    target = (w - cut(here)).to(raw.dtype)
    size = (w - target.double()).norm()
    other = cut(away)
    scale = float(size / other.norm())
    control = (w - other * scale).to(raw.dtype)
    union = sorted(set(here["ids"] + away["ids"]))

    def remove(ids):
        a = raw.clone()
        a[:, ids] = 0
        return a

    def keep(ids):
        a = torch.zeros_like(raw)
        a[:, ids] = raw[:, ids]
        return a

    edits = {
        "clean": raw.clone(),
        "matrix": target.to(raw.device),
        "other_matrix": control.to(raw.device),
        "columns": remove(here["ids"]),
        "matched": remove(here["matched"]),
        "foreign": remove(away["ids"]),
        "union": remove(union),
        "only": keep(union),
        "zero": torch.zeros_like(raw),
    }
    # Reload removed columns by index, leaving the original tensor untouched.
    restored = edits["union"].clone()
    restored[:, union] = edits["only"][:, union]
    check(restored.equal(raw), "reassembly")
    edits["restore"] = restored
    for j, (key, match) in enumerate(zip(here["ids"], here["matched"], strict=True)):
        edits[f"rank{j}"] = remove([key])
        edits[f"pair{j}"] = remove([match])
    info = {
        "union": union,
        "scale": scale,
        "frobenius": {
            k: float((w - v.cpu().double()).norm()) for k, v in edits.items()
        },
        "matrices": {k: digest(v) for k, v in edits.items()},
    }
    return edits, info


def exchange(x, indices):
    z = x.clone()
    z[:, indices] = x[:, indices].unflatten(0, (-1, 4)).roll(-1, 1).flatten(0, 1)
    return z


def activation(z, here, centered):
    w = z.double()
    if centered:
        w = w - here["center"].to(z.device)
    q = here["q"].to(z.device)
    return (z.double() - (w @ q) @ q.T).to(z.dtype)


def project(x, w):
    # Repeat the exact 4096-row GEMM shape. Only the 64 last-token rows
    # are read by the final mixer and LM head.
    grid = x.new_zeros(64, 64, x.shape[-1])
    grid[:, -1] = x
    return linear(grid.flatten(0, 1), w).view(64, 64, -1)[:, -1].contiguous()


def calibrate(layout, cache, raw):
    labels = [w[-1] for b in layout[:6] for w in b["words"]]

    def means(field, family):
        t = cache[field][:6].flatten(0, 1).float()
        result = []
        for c in family:
            ix = [i for i, v in enumerate(labels) if v == c]
            check(len(ix) == 32, "calibration only")
            result.append(t[ix].mean(0))
        return torch.stack(result)

    return [
        fit(means("input", letters), means("shared", letters), raw)
        for letters in p.FAMILIES
    ]


def replay(lm, head, data, edits, here, native):
    x = data["input"]
    z = data["shared"]
    clean = edits["clean"]
    zeros = {"last": torch.zeros(len(x), device=x.device, dtype=torch.long)}
    scores = {}
    movement = {}
    for arm in plan.ARMS:
        if arm in plan.SWAPS:
            cols = here["ids" if arm == "swap" else "matched"]
            out = project(exchange(x, cols), clean)
        elif arm in ("output", "centered"):
            out = activation(z, here, arm == "centered")
        else:
            out = project(x, edits[arm])
        if arm == "matrix":
            matrix = out
        if arm == "output":
            movement["matrix_vs_output"] = (
                (matrix.float() - out.float()).norm(dim=1).tolist()
            )
        movement[arm] = (out.float() - z.float()).norm(dim=1).tolist()
        state = plane.states(data, out)
        answer = base.output(lm, head, state[:, None], zeros)
        if arm in ("clean", "restore"):
            check(
                out.equal(z) and state.equal(data["final"]) and answer == native,
                "replay " + arm,
            )
        scores[arm] = answer
    return {"scores": scores, "movement": movement}


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"quill_edit-{job}.json"
    original = dest.parent / f"pivot-380/quill-{job}.json"
    private = folder / f"quill-{job}.safetensors"
    check(dest.name == "pivot-381" and not path.exists(), "destination")
    spec = p.spec()
    ref = preflight.read(original)
    check(
        ref["job"] == job
        and ref["spec"] == spec
        and ref["tokens"] == plan.TOKENS[job]
        and ref["permutation_layers"] == 40
        and collect.file_hash(private) == ref["cache"],
        "cache link",
    )
    lm, head, tok = base.load(packed)
    layout = p.layout(job)
    check(lab_plan.digest(p.encode(tok, layout)) == ref["tokens"], "tokens")
    idx = source / "model.safetensors.index.json"
    check(collect.file_hash(idx) == spec["index"], "index")
    index = preflight.check_index(preflight.read(idx))
    check(
        collect.check_source(lm.layers[39], source, index) == ref["weight"],
        "original matrix",
    )
    raw = lm.layers[39].mlp.shared_expert.down_proj.weight
    cache = load_file(private, device="cuda:0")
    check(
        all(v.shape[0:2] == (30, 64) and v.isfinite().all() for v in cache.values()),
        "segments",
    )
    tick = time.monotonic()
    fits = calibrate(layout, cache, raw)
    banks = []
    rows = []
    for i, here in enumerate(fits):
        edits, info = weight_bank(raw, here, fits[1 - i])
        banks.append({**here["summary"], **info})
        for j, b in enumerate(layout):
            if j < 6 or b["group"] // 2 != i:
                continue
            data = {k: v[j] for k, v in cache.items()}
            rows.append(
                {"batch": j, **replay(lm, head, data, edits, here, ref["native"][j])}
            )
        check(digest(raw) == ref["weight"], "weight mutation")
        print(
            "alphabet",
            i,
            "batches",
            len(rows),
            "elapsed",
            round(time.monotonic() - tick, 2),
            flush=True,
        )
    result = {
        "job": job,
        "spec": spec,
        "secondary": lab_plan.digest(plan.PLAN),
        "source": collect.file_hash(original),
        "weight": ref["weight"],
        "arms": list(plan.ARMS),
        "norms": raw.cpu().double().norm(dim=0).tolist(),
        "banks": banks,
        "records": rows,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
