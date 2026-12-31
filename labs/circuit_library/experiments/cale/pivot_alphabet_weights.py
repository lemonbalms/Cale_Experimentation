"""Make a BF16 head-column edit on CPU, with a separately loaded repair."""

import hashlib

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_tributary_bridge as base
from experiments.cale.causal_stats import check

digest = base.pre.digest


def source_rows(source):
    path = source / "model.safetensors.index.json"
    check(base.pre.sha(path) == p.spec()["index"], "checkpoint")
    index = preflight.check_index(preflight.read(path))
    key = "lm_head.weight"
    with safe_open(source / index[key], framework="pt", device="cpu") as f:
        return f.get_slice(key)[32:90, :].contiguous()


def check_letters(tok):
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
        check(tok.encode(c, add_special_tokens=False) == [ord(c) - 33], "single letter")


def basis(rows, w):
    contrast = (rows[:25] - rows[25]) @ w
    u, r = torch.linalg.qr(contrast.T, mode="reduced")
    check(
        u.shape == (256, p.RANK)
        and r.diag().abs().min() > 1e-8
        and torch.allclose(
            u.T @ u, torch.eye(p.RANK, dtype=u.dtype), atol=1e-10, rtol=0
        )
        and (contrast - contrast @ u @ u.T).norm() < 1e-10 * contrast.norm(),
        "letter basis",
    )
    return u


def weights(w, letters, path):
    check(
        w.device.type == letters.device.type == "cpu"
        and w.shape == (2048, 4096)
        and letters.shape == (58, 2048)
        and w.dtype == letters.dtype == torch.bfloat16,
        "weight layout",
    )
    cols = base.columns([7])
    original = w.index_select(1, cols)
    a = original.double()
    upper, lower = letters[:26].double(), letters[32:].double()
    u = basis(upper, a)
    rotations = {
        "cut": u,
        "lower": basis(lower, a),
        "peer": basis(upper, w.index_select(1, base.columns([6])).double()),
        "shift": u.roll(p.SHIFT, 0),
    }
    rotations["scaled"] = rotations["shift"]
    packed = {"columns": cols, "original": original, "basis": u.contiguous()}
    if not path.exists():
        save_file(packed, str(path))
    saved = load_file(str(path))
    check(
        set(saved) == set(packed)
        and all(
            saved[k].dtype == v.dtype and saved[k].equal(v) for k, v in packed.items()
        ),
        "stored repair",
    )
    meta = {
        "plan": lab_plan.digest(p.PLAN),
        "letters": digest(letters),
        "source": digest(original),
        "basis": hashlib.sha256(u.contiguous().numpy().tobytes()).hexdigest(),
        "edits": {},
    }
    ops = {}
    removed = a @ u @ u.T
    # Each change is low rank before rounding. Do not claim BF16 preserves rank.
    for k, b in rotations.items():
        update = a @ b @ b.T
        scale = float(removed.norm() / update.norm()) if k == "scaled" else 1.0
        changed = (a - update * scale).to(w.dtype)
        ops[k] = w.index_copy(1, cols, changed)
        meta["edits"][k] = {
            "overlap": float((u.T @ b).square().sum() / p.RANK),
            "scale": scale,
            "norm": float((changed.double() - a).norm()),
            "hash": digest(changed),
        }
    keep = removed.to(w.dtype)
    ops["only"] = w.index_copy(1, cols, keep)
    meta["kept"] = digest(keep)
    meta["projection"] = digest(w)
    e = meta["edits"]
    check(abs(e["scaled"]["norm"] / e["cut"]["norm"] - 1) < 0.01, "matched edit norm")
    contrast = upper[:25] - upper[25]
    ref = contrast @ a
    meta["onlyError"] = float((contrast @ keep.double() - ref).norm() / ref.norm())
    meta["residual"] = float(
        (contrast @ ops["cut"].index_select(1, cols).double()).norm() / ref.norm()
    )
    check(meta["onlyError"] < 0.02 and meta["residual"] < 0.02, "direct readout")
    repaired = ops["cut"].index_copy(1, saved["columns"], saved["original"])
    check(repaired.view(torch.int16).equal(w.view(torch.int16)), "bitwise repair")
    others = base.columns([h for h in range(16) if h != 7])
    check(
        all(
            op.index_select(1, others).equal(w.index_select(1, others))
            for op in ops.values()
        ),
        "other heads",
    )
    ops["restore"] = repaired
    return ops, meta
