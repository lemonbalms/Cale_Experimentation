"""Sparse down-projection edits and reversible channel overlays. No checkpoint writes."""

import hashlib
from contextlib import contextmanager

import numpy as np
import torch

from experiments.cale import wsp_harness
from experiments.cale import wsp_plan as plan


def parent(w):
    return np.stack([(m.lookup.cpu().numpy() >= 0) for m in w.layers])


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def packed_id(mask):
    return hashlib.sha256(np.packbits(mask, bitorder="little").tobytes()).hexdigest()


def pick(scores, valid, keep):
    if (
        not 0 < keep <= 1
        or scores.shape != valid.shape
        or valid.dtype != np.bool_
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid channel ranking")
    idx = np.flatnonzero(valid)
    n = round(len(idx) * keep)
    if not n:
        raise ValueError("empty library entry")
    # Fixed permutation breaks exact ties without favoring early layers.
    np.random.default_rng(plan.RULES["seed"]).shuffle(idx)
    order = np.argsort(-scores.ravel()[idx], kind="stable")
    out = np.zeros_like(valid)
    out.flat[idx[order[:n]]] = True
    return out


def compose(members, energies, valid, keep):
    if (
        len(members) < 2
        or len(members) != len(energies)
        or any(np.any(m & ~valid) for m in members)
    ):
        raise ValueError("invalid sources")
    # Preserve every channel shared across all specialists first. Each task gets one vote.
    score = np.zeros(valid.shape, np.float32)
    for m, e in zip(members, energies, strict=True):
        if not np.isfinite(e).all() or e.shape != valid.shape or not e.max() > 0:
            raise ValueError("empty energy")
        score += m.astype(np.float32) + np.sqrt(e / e.max()) / (2 * len(members))
    return pick(score, valid, keep)


def propose(w):
    dz = np.load(w.root / "observe" / "contrast.npy", allow_pickle=False)
    valid = parent(w)
    if dz.shape != valid.shape or not np.isfinite(dz).all():
        raise ValueError("invalid contrast")
    ranked = []
    for i, m in enumerate(w.layers):
        x = torch.as_tensor(dz[i][valid[i]], device=m.down.device)
        # Chunk to bound temporary allocations on shared devices.
        u = sum(
            a.float().T @ b
            for a, b in zip(m.down.split(4096), x.split(4096), strict=True)
        )
        norm = float(u.norm())
        if not norm > 0:
            continue
        u /= norm
        proj = torch.cat([a.float() @ u for a in m.down.split(4096)])
        idx = torch.argsort(x * proj, descending=True, stable=True)[
            : plan.RULES["rows"]
        ]
        ranked.append((norm, i, idx.cpu(), u.cpu()))
    if len(ranked) < plan.RULES["layers"]:
        raise ValueError("insufficient layer support")
    return sorted(ranked, key=lambda x: -x[0])[: plan.RULES["layers"]]


def build(w, directions, strength, randomized=False):
    if strength not in plan.RULES["edits"]:
        raise ValueError("unregistered strength")
    rng = torch.Generator().manual_seed(plan.RULES["seed"])
    result = {}
    for _, i, idx, u in directions:
        a = w.layers[i].down
        orig = a.index_select(0, idx.to(a.device)).cpu().float()
        delta = -strength * (orig @ u)[:, None] * u[None, :]
        if randomized:
            r = torch.randn(delta.shape, generator=rng)
            delta = r * (delta.norm(dim=1) / r.norm(dim=1))[:, None]
        result[str(i) + ".idx"] = idx
        result[str(i) + ".rows"] = (orig + delta).to(a.dtype)
    return result


def validate(w, patch):
    ids = {int(k.split(".")[0]) for k in patch}
    if len(ids) != plan.RULES["layers"] or set(patch) != {
        str(i) + "." + s for i in ids for s in ("idx", "rows")
    }:
        raise ValueError("invalid patch layout")
    for i in sorted(ids):
        if not 0 <= i < len(w.layers):
            raise ValueError("layer outside checkpoint")
        a = w.layers[i].down
        idx, rows = patch[f"{i}.idx"], patch[f"{i}.rows"]
        n = plan.RULES["rows"]
        if (
            idx.dtype != torch.long
            or idx.shape != (n,)
            or len(idx.unique()) != n
            or idx.min() < 0
            or idx.max() >= len(a)
            or rows.shape != (n, a.shape[1])
            or rows.dtype != a.dtype
            or not torch.isfinite(rows).all()
        ):
            raise ValueError("bad patch rows")
        idx = idx.to(a.device)
        before = a.index_select(0, idx).cpu()
        name = f"layers.{i}.experts.down"
        wsp_harness.check_edit_allowed({name: rows}, {name: before})
        if (
            torch.equal(before, rows)
            or (rows.float() - before.float()).norm() > before.float().norm()
        ):
            raise ValueError("empty or excessive edit")
        yield a, idx, before, rows


@contextmanager
def apply(w, patch=None, mask=None):
    """Restore even when a run fails. Only the in-memory model is touched."""
    edits = list(validate(w, patch)) if patch is not None else []
    if mask is not None:
        valid = parent(w)
        if (
            mask.shape != valid.shape
            or mask.dtype != np.bool_
            or (mask & ~valid).any()
            or not mask.any()
        ):
            raise ValueError("invalid submask")
    backups = []
    try:
        for a, idx, before, rows in edits:
            backups.append((a, idx, before))
            a.index_copy_(0, idx, rows.to(a.device))
            if not torch.equal(a.index_select(0, idx).cpu(), rows):
                raise RuntimeError("edit mismatch")
        if mask is not None:
            for m, mk, v in zip(w.layers, mask, valid, strict=True):
                a = m.gate
                idx = torch.as_tensor(np.flatnonzero(~mk[v]), device=a.device)
                if idx.numel():
                    backups.append((a, idx, a.index_select(0, idx).cpu()))
                    a.index_fill_(0, idx, 0)
        yield
    finally:
        failed = False
        for a, idx, before in reversed(backups):
            a.index_copy_(0, idx, before.to(a.device))
            failed |= not torch.equal(a.index_select(0, idx).cpu(), before)
        if failed:
            raise RuntimeError("restore failed; discard worker")
