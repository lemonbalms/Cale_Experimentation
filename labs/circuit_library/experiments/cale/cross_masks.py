"""Reproducible masks for the fourth study. No checkpoints are modified."""

import hashlib

import numpy as np

from experiments.cale import geometry, protocol

STUDY = "cross-domain-4"
PRIMARY = 65
SECONDARY = 55
CUTS = (PRIMARY, SECONDARY, 50, 60, 70, 75)
DOMAINS = ("math", "capital")
SEEDS = (101, 202, 303)
SOURCES = ("a", "b", "equal")
METHODS = (*SOURCES, *(f"expert-{s}" for s in SEEDS))
TOTALS = {"finished": 79, "free": 680, "choice": 6320}


def jobs():
    yield "baseline", True
    for cut in CUTS:
        for method in METHODS:
            for domain in DOMAINS:
                name = f"{cut}-{method}-{domain}"
                yield name, cut == PRIMARY or (cut == SECONDARY and method == "a")
        yield f"{cut}-blend", cut in (PRIMARY, SECONDARY)


def priorities(scores):
    """Activation ranks with the same deterministic tie order as the earlier runs."""
    if (
        scores.ndim != 3
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or (scores.max((1, 2)) == 0).any()
    ):
        raise ValueError("bad scores")
    tie = np.random.default_rng(protocol.SEED).permutation(scores.size)
    order = tie[np.argsort(-scores.ravel()[tie], kind="stable")]
    ranks = np.empty(scores.size, dtype=np.int32)
    ranks[order] = np.arange(scores.size, dtype=np.int32)
    return ranks.reshape(scores.shape)


def selected(rank, cut):
    return rank < round(rank.size * (100 - cut) / 100)


def combine(math, capital, cut):
    """All shared channels, then half from each exclusive region in its own rank order."""
    x, y = selected(math, cut), selected(capital, cut)
    shared = x & y
    need = int(x.sum() - shared.sum())
    for rank, region, n in (
        (math, x & ~y, need // 2),
        (capital, y & ~x, need - need // 2),
    ):
        indices = np.flatnonzero(region)
        if len(indices) != need:
            raise ValueError("unbalanced source sizes")
        if n:
            best = np.argpartition(rank.ravel()[indices], n - 1)[:n]
            shared.ravel()[indices[best]] = True
    return shared


def make_masks(scores):
    ranks = {name: priorities(x) for name, x in scores.items()}
    for cut in CUTS:
        for name, rank in ranks.items():
            yield f"{cut}-{name}", selected(rank, cut)
        yield f"{cut}-blend", combine(ranks["a-math"], ranks["a-capital"], cut)
    for seed in SEEDS:
        order = geometry.ranks(
            np.random.default_rng(seed).random(ranks["a-math"].shape)
        )
        for domain in DOMAINS:
            for cut in CUTS:
                budget = selected(ranks["a-" + domain], cut).sum(axis=2, keepdims=True)
                yield f"{cut}-expert-{seed}-{domain}", order < budget


def packed(mask):
    if mask.dtype != np.bool_:
        raise ValueError("binary keep mask required")
    return np.packbits(mask.ravel(), bitorder="little").tobytes()


def unpack(data, shape):
    n = int(np.prod(shape))
    if len(data) != (n + 7) // 8:
        raise ValueError("wrong packed size")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if bits[n:].any():
        raise ValueError("nonzero padding")
    return bits[:n].reshape(shape).astype(bool)


def read_mask(out, name, info):
    data = (out / "masks" / (name + ".bits")).read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError("mask hash mismatch")
    value = unpack(data, protocol.SHAPE)
    if int(value.sum()) != info["kept"]:
        raise ValueError("mask total mismatch")
    return value


def measure(out, verify=False):
    scores = {}
    for source in SOURCES:
        for domain in DOMAINS:
            key = f"{source}-{domain}"
            z = np.load(out / "scores" / (key + ".npy"), allow_pickle=False)
            if z.shape != protocol.SHAPE or z.dtype != np.float32:
                raise ValueError("unexpected score array")
            scores[key] = z
    if not verify:
        (out / "masks").mkdir(exist_ok=True)
    stats = {}
    for name, keep in make_masks(scores):
        cut, method = name.split("-", 1)
        expected = round(keep.size * (100 - int(cut)) / 100)
        if keep.sum() != expected:
            raise ValueError("different budgets")
        raw = packed(keep)
        path = out / "masks" / (name + ".bits")
        if not verify:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(path)
        info = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "kept": expected,
            "live_experts": int(keep.any(axis=2).sum()),
            "full_experts": int(keep.all(axis=2).sum()),
        }
        if method.startswith("expert-"):
            active = f"{cut}-a-{method.split('-')[-1]}"
            counts = read_mask(out, active, stats[active]).sum(axis=2)
            if not np.array_equal(counts, keep.sum(axis=2)):
                raise ValueError("per-expert quota changed")
        if method in scores:
            info["unobserved"] = int((keep & (scores[method] == 0)).sum())
        if not np.array_equal(read_mask(out, name, info), keep):
            raise ValueError("mask failed readback")
        stats[name] = info
    if set(stats) != {name for name, _ in jobs() if name != "baseline"}:
        raise ValueError("incomplete mask grid")
    return stats
