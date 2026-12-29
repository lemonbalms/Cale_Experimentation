"""Intervene on the carried vector at L39. All later computation is live."""

from functools import partial

import torch

from experiments.cale import causal_glyph as p
from experiments.cale import causal_normswap_gpu as split
from experiments.cale.causal_stats import check

rt = split.rt
axis = split.axis
old = split.old
FROZEN = {
    280199: "e40e895a7fbff33f685c57b73f7cbdf6050d49034a0dd6cae78268221a6ee567",
    280200: "5be22ab469f9fce752856396acc09271538a2e14fb24b79c3d98cbf943692d55",
}


def basis(w):
    x = w.double()
    _, s, v = torch.linalg.svd(x - x.mean(0), full_matrices=False)
    check(s[2] > 1e-6 and s[3] < 1e-10, "output rank")
    return v[:3].contiguous()


def project(x, q):
    y = x.reshape(-1, 4, q.shape[1])
    return ((y @ q.T) @ q).reshape_as(x)


def exact_pair(a, b):
    """TwoSum. Keep the low part lost by the rounded sum."""
    hi = a + b
    step = hi - a
    return hi, (a - (hi - step)) + (b - step)


def pieces(x, y, spaces):
    delta = y.double() - x.double()
    norm = axis.length(delta)
    check((norm > 0).all(), "unchanged carry")
    code, other = [project(delta, q) for q in spaces]
    rest, low = exact_pair(delta, -code)
    naive, rounding = exact_pair(code, rest)
    joined = naive + (rounding + low)
    check(torch.equal(joined, delta), "compensated split")
    lost = ((x.double() + naive).to(x.dtype) != y).flatten(1).sum(1)
    err = axis.length(joined - delta) / norm
    dot = axis.dot(code, rest).abs() / norm.square()
    check(((err < 1e-9) & (dot < 1e-9)).all(), "orthogonal split")
    idx = torch.arange(len(x), device=x.device) ^ 2
    edits = {
        "carry": delta,
        "code": code,
        "rest": rest,
        "other": other,
        "cross": delta[idx],
        "join": joined,
    }
    info = {
        "join_error": err.tolist(),
        "uncompensated_mismatch": lost.tolist(),
        "orthogonality": dot.tolist(),
        "norm": norm.tolist(),
    }
    return edits, info


def groups(z):
    return dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))


def intervene(mid, residual, update, log, *, spaces):
    d, r, a = map(groups, (mid[:, -1:], residual, update))
    for k, start in p.ORIGIN.items():
        check(torch.equal(d[k], d[start]), "unclean arm")
    for k in ("base", "via", "last", "cut", "reset", "open"):
        check(torch.equal(d[k], r[k] + a[k]), "sum")
    log["split"] = {}
    for prefix, start, end, donor in (
        ("", "base", "last", "via"),
        ("r", "via", "cut", "base"),
    ):
        x = r[start]
        y = r[end]
        check(torch.equal(y, r[donor]), "carry source")
        changes, info = pieces(x, y, spaces)
        for name, change in changes.items():
            tag = prefix + name
            rec = (x.double() + change).to(x.dtype)
            d[tag].copy_(rec + a[start])
            if name == "join":
                check(
                    torch.equal(rec, y) and torch.equal(d[tag], d[prefix + "carry"]),
                    "reassembly",
                )
                continue
            achieved = d[tag].double() - d[start].double()
            length = axis.length(change)
            actual = axis.length(achieved)
            cosine = axis.dot(achieved, change) / (actual * length).clamp_min(1e-30)
            info[name] = {
                "length": length.tolist(),
                "actual": actual.tolist(),
                "cos": cosine.tolist(),
                "roundoff": axis.length(achieved - change).tolist(),
                "parallel": axis.length(project(achieved, spaces[0])).tolist(),
            }
            arms = {start: d[start], tag: d[tag]}
            rt.rotated(arms, log, tag, start, slice(None))
            for rot in p.ROT:
                k = tag + "_" + rot
                d[k].copy_(arms[k])
        log["split"][start] = info


def context(log):
    names = log["ids"]
    for i, rid in enumerate(names):
        parts = rid.split("-")
        check(int(parts[-2]) == i // 2 % 2 and int(parts[-1]) == i % 2, "layout index")
        parts[-2] = str(1 - int(parts[-2]))
        check("-".join(parts) == names[i ^ 2], "wrong donor")


def bounded(layer, run, h, log, hook):
    check(
        len(p.ARMS) == len(split.p.ARMS) and p.ANCHOR == split.p.ARMS[:18],
        "reduction anchors",
    )
    inner = layer.mlp.experts
    wrapper = split.SplitExperts(inner, p.BATCH * h.shape[1])
    layer.mlp.experts = wrapper
    try:
        z = old.final_forward(layer, run, h, log, intervene=hook)
        check(wrapper.verified, "overlap")
        log["reduction"] = True
        return z
    finally:
        layer.mlp.experts = inner


def final_forward(layer, run, h, log, *, spaces):
    context(log)
    log["head"] = p.HEAD["sha"]
    return bounded(layer, run, h, log, partial(intervene, spaces=spaces))


def program(i, z, log):
    if i < 38:
        return old.program(i, z, log)
    if i == 38:
        _, up, _ = old.program(i, z, log)
        d = {k: up[k] for k in p.ANCHOR}
        for k, start in p.ORIGIN.items():
            d[k] = d[start]
    else:
        d = groups(z)
    for k in p.ARMS[len(p.MIDDLE) + 2 :]:
        origin = p.ORIGIN.get(k, "base" if k.startswith("last") else "via")
        check(torch.equal(d[k][:, :-1], d[origin][:, :-1]), "changed prefix")
    old.old.prev.verify_history(d)
    return p.ARMS, d, p.IDENTITY


def main(m=p):
    torch.set_num_threads(2)
    args = axis.base.line.gpu.link.parser()
    check(rt.lab_plan.digest(m.contract()) == FROZEN[m.SEED], "rules changed")
    tok = rt.preflight.check_tokenizer(args["packed"])
    head, meta = p.weights(args["source"], args["packed"], tok)
    check(meta == p.HEAD, "weights changed")
    spaces = [basis(w).cuda() for w in head.chunk(2)]
    with rt.relay_runtime.bounded():
        rt.execute(
            args, m, program, final_forward=partial(final_forward, spaces=spaces)
        )


if __name__ == "__main__":
    main()
