"""Run fixed-dose writes and counterfactual final-position reads on the original weights."""

from functools import partial

import torch

from experiments.cale import pivot_axis_gpu as a
from experiments.cale import pivot_locus_gpu as c
from experiments.cale import pivot_stride as p
from experiments.cale.causal_stats import check

norm = c.norm


def fixed_rows(study, layer, repair):
    if study.key == "stride":
        return {
            "half": 0.5,
            "equal": 1.0,
            "high": 1.5,
            "undo": 1.0,
            **(
                {"focus": 1.0}
                if layer == 34
                else {"rest": 1.0, "add.rotate": 1.0, "add.other": 1.0}
            ),
        }
    return {
        k: 1.0
        for k in study.ARMS[1:]
        if layer != 34 or k == "undo" or opened_at(k, 34, repair)
    }


def opened_at(k, i, repair):
    # Repair by exchanging the current cut with its full-dose twin. Keep
    # the expert batch composition fixed for exact BF16 comparisons.
    if repair and k in ("equal", f"cut{i}"):
        return k != "equal"
    return p.reads(k, i)


def write(kernel, kernels, start, y, run, *, study, basis, group, layer, repair=False):
    I = study.I
    d, other, means = (b[group] for b in basis)
    raw = a.pack(run(kernel, y))
    dest = (slice(None), slice(None), slice(None), slice(start, None), -2)
    x = raw[dest]
    out = raw.clone()
    v = out[dest]
    signed = (means.flip(0) - means)[:, None]
    fixed = fixed_rows(study, layer, repair)
    ix = [I[k] for k in fixed]
    delta = d.new_tensor(list(fixed.values()))[:, None, None] * signed
    goal = (d * delta[..., None]).expand(-1, -1, 2, -1)
    v[ix] = a.edge.match(x[ix], goal, goal)[0]
    undo = I["undo"]
    check(not v[undo].equal(x[undo]), "empty undo")
    if layer == 32:
        check(v[undo].equal(v[I["equal"]]), "initial dose")
    v[undo] = a.pack(run(kernels["restore"], y))[dest][undo]
    if study.key == "stride":
        no = a.pack(run(kernels["lag1"], y))
        pos = a.dot(x.float() - no[dest].float(), d)
        ix = [I[k] for k in ("self", "mid", "preset")]
        target = torch.stack([means, means.mean().expand_as(means), means.flip(0)])
        adjust = target[:, :, None] - pos[ix]
        v[ix] = (x[ix].float() + adjust[..., None] * d).to(x.dtype)
        pairs = [("equal", "equal"), ("high", "high")]
        if layer == 34:
            pairs.append(("add", "equal"))
        ctrl = [I[k + "." + t] for k, _ in pairs for t in p.prior.CONTROL]
        refs = [I[k] for _, k in pairs for _ in p.prior.CONTROL]
        target = v[refs].float() - x[refs].float()
        direction = torch.stack([a.edge.rotate(d), other]).repeat(len(pairs), 1)
        axes = direction[:, None, None, :] * signed.sign()[..., None]
        v[ctrl], before, after = c.matched(x[ctrl], axes.expand_as(target), target, d)
        measures = (before, after)
    else:
        measures = ()
    # Measurements on every row, including unchanged and trajectory controls.
    diff = v.float() - x.float()
    primary = torch.stack(
        (norm(diff), norm(x.float()), a.dot(diff, d) * signed.sign()), -1
    )
    check(out[0].equal(raw[0]) and out[undo].equal(raw[0]), "weight repair")
    check(
        out[..., :start, :].equal(raw[..., :start, :])
        and out[..., :-2].equal(raw[..., :-2])
        and out[..., -1].equal(raw[..., -1]),
        "off-site edit",
    )
    return out.flatten(0, 2), primary, *measures


def reroute(study, h, i, repair=False):
    """Only row -2 can convey an upstream change after 34. Each row keeps its own query."""
    if i <= 34:
        return h
    z = a.pack(h)
    mixed = z.clone()
    I = study.I
    for k in study.ARMS[2:-1]:
        opened = opened_at(k, i, repair)
        mixed[I[k], :, :, -2] = z[I["equal" if opened else "rest"], :, :, -2]
    check(
        mixed[:, :, :, :-2].equal(z[:, :, :, :-2])
        and mixed[:, :, :, -1].equal(z[:, :, :, -1]),
        "changed query",
    )
    return mixed.flatten(0, 2)


def check_routes(study, h, i):
    z = a.pack(h)
    I = study.I
    for k in study.ARMS[3:-1]:
        use = [p.reads(k, t) for t in p.TIMES if t <= i]
        anchor = I["equal"] if not use or use[-1] else I["rest"]
        check(z[I[k], :, :, :-1].equal(z[anchor, :, :, :-1]), "source divergence")
        if len(set(use)) <= 1:
            check(z[I[k]].equal(z[anchor]), "query divergence")
    if i < 34:
        check(z[I["equal"]].equal(z[I["rest"]]), "early divergence")


def audit_repair(study, nxt, repaired, i):
    z = a.pack(nxt)
    back = a.pack(repaired)
    j = study.I[f"cut{i}"]
    ref = study.I["equal"]
    order = list(range(16))
    order[j], order[ref] = ref, j
    check(back.equal(z[order]), f"failed read repair at {i}")
    return norm(
        (z[j, :, :, -1].float() - back[j, :, :, -1].float()).flatten(2)
    ).tolist()


def lens(lm, head, h, group):
    # Fixed final readout at intermediate boundaries is a diagnostic only.
    logits = head(lm.hyper_connection_mixer(h[:, -1:])).squeeze(1)
    ids = [ord(k) - 33 for k in p.PAIRS[group]]
    v = a.pack(logits[:, ids].float())
    check(torch.isfinite(v).all() and v[-1].equal(v[0]), "lens repair")
    return v.tolist()


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis):
    route = study.key == "reread"

    def run(repair):
        source = reroute(study, h, i, repair) if route else h
        if i not in p.LAYERS:
            return a.st.forward(layer, b, source)
        return receive(
            layer,
            b,
            source,
            at,
            i,
            None,
            {"reads": []} if repair else row,
            intervention=partial(
                write, study=study, basis=basis, group=group, layer=i, repair=repair
            ),
        )

    nxt = run(False)
    if route:
        check_routes(study, nxt, i)
        if i in p.TIMES:
            row.setdefault("recovery", []).append(
                [i, audit_repair(study, nxt, run(True), i)]
            )
    row.setdefault("lens", []).append([i, lens(lm, head, nxt, group)])
    return nxt


if __name__ == "__main__":
    args = vars(a.base.cli().parse_args())
    key = {"pivot-" + groups[0]: key for key, groups in p.GROUPS.items()}[
        args["dest"].name
    ]
    a.run(**args, study=p.Study(key), step=step, key=key)
