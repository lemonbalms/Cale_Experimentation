"""Intervene on readout directions in shared head coordinates and check BF16 doses."""

import hashlib

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_alphabet_weights as old
from experiments.cale import pivot_concord as p
from experiments.cale import pivot_tributary_bridge as base
from experiments.cale.causal_stats import check
from experiments.cale.pivot_anise_math import match


def split(a, b):
    """Order head 7 principal vectors by their squared projection onto head 6."""
    left, values, _ = torch.linalg.svd(a.T @ b, full_matrices=False)
    k = p.SPLIT
    check(
        values.numel() == 2 * k + 1
        and values[k - 1] > values[k] + 1e-9
        and values[k] > values[k + 1] + 1e-9,
        "ambiguous principal bands",
    )
    full = a @ left
    z = a - b @ (b.T @ a)
    free, r = torch.linalg.qr(z, mode="reduced")
    check(
        r.diag().abs().min() > 1e-8
        and (free.T @ b).abs().max() < 1e-9
        and torch.allclose(free @ r, z, atol=1e-10, rtol=0),
        "orthogonal residual",
    )
    check(
        torch.allclose(full @ full.T, a @ a.T, atol=1e-10, rtol=0)
        and torch.allclose(
            (full.T @ b).square().sum(1), values.square(), atol=1e-10, rtol=0
        ),
        "principal reconstruction",
    )
    return {
        "near": full[:, :k],
        "far": full[:, -k:],
        "orthogonal": free,
    }, values.square().tolist()


def sha(x):
    return hashlib.sha256(
        x.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def build(w, letters, folder, job):
    ops, prior = old.weights(w, letters, folder / f"alphabet-{job}.safetensors")
    cols = {h: base.columns([h]) for h in p.HEADS}
    blocks = {h: w.index_select(1, c) for h, c in cols.items()}
    u, v = [old.basis(letters[:26].double(), blocks[h].double()) for h in p.HEADS]
    parts, overlap = split(u, v)
    check(sha(u) == prior["basis"], "inconsistent uppercase basis")
    pack = {
        "original6": blocks[6],
        "original7": blocks[7],
        "basis6": v.contiguous(),
        **{k: q.contiguous() for k, q in parts.items()},
    }
    f = folder / f"concord-{job}.safetensors"
    if not f.exists():
        save_file(pack, str(f))
    saved = load_file(str(f))
    check(
        set(saved) == set(pack)
        and all(sha(saved[k]) == sha(x) and x.equal(saved[k]) for k, x in pack.items()),
        "saved components",
    )

    def drop(h, q):
        x = blocks[h].double()
        return (x - (x @ q) @ q.T).to(w.dtype)

    for name in parts:
        ops[name] = w.index_copy(1, cols[7], drop(7, saved[name]))
    ops["sixOff"] = w.index_copy(1, cols[6], drop(6, saved["basis6"]))
    ops["bothOff"] = ops["cut"].index_copy(
        1, cols[6], ops["sixOff"].index_select(1, cols[6])
    )
    for before, h, expected in [
        ("bothOff", 6, "cut"),
        ("bothOff", 7, "sixOff"),
        ("cut", 7, "restore"),
        ("sixOff", 6, "restore"),
    ]:
        restored = ops[before].index_copy(1, cols[h], saved[f"original{h}"])
        check(
            restored.view(torch.int16).equal(ops[expected].view(torch.int16)),
            "separate repair",
        )
    rest = base.columns([h for h in range(16) if h not in p.HEADS])
    check(
        all(
            op.index_select(1, rest).equal(w.index_select(1, rest))
            for op in ops.values()
        ),
        "collateral edit",
    )
    meta = {
        "alphabet": prior,
        "cos2": overlap,
        "pieces": {k: sha(v) for k, v in saved.items()},
        "operators": {k: sha(v) for k, v in ops.items()},
        "norms": {
            k: float((v.float() - w.float()).double().norm()) for k, v in ops.items()
        },
    }
    return ops, meta


def scale_to(origin, point, reference):
    """Scale the control vector to the treatment length after BF16 casting."""
    x = origin.double()
    d, v = point.double() - x, reference.double() - x
    target, direction = [s.norm(dim=-1, keepdim=True) for s in (d, v)]
    scaled = v * (target / direction.clamp_min(1e-30))
    pair = match(x, torch.stack([d, scaled]), origin.dtype)
    check(pair[0].equal(point), "rounded treatment")
    actual = pair[1].double() - x
    lengths = torch.stack([target[..., 0], direction[..., 0], actual.norm(dim=-1)], -1)
    return pair[1], lengths
