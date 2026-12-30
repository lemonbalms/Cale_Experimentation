"""Cross native and double precision at four boundaries on a fixed BF16 source."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_kiwi_path as kiwi
from experiments.cale import pivot_mango as p
from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_palm_gpu as palm
from experiments.cale import pivot_teak_edges as column
from experiments.cale.causal_stats import check


def write(r, shared):
    return r["z"] + palm.write(
        r["routed"], shared.to(r["mid"].dtype), r["gate"], r["mlp_gain"]
    )


def precise_write(r, shared):
    # Keep the *actual* shared sigmoid and stream gains in both calculations.
    product = r["routed"].double() + shared.double() * r["gate"].sigmoid().double()
    return r["z"].double() + (
        product[:, None, :] * r["mlp_gain"].double()[:, :, None]
    ).flatten(1)


def precise_mix(z, source, scale):
    a = z.double().reshape(len(z), 4, -1) * source[1].double().reshape(len(z), 4, 1)
    a = a * (1 + scale.double().reshape(1, 4, -1))
    return (a * source[2].double().reshape_as(a)).mean(1)


def response(mid, W, r, weights, source, rows, read):
    dtype = mid.dtype
    values = {}
    for a in (0, 1):
        proj = F.linear(mid.double(), W.double()) if a else column.project(mid, W)
        for b in (0, 2):
            state = precise_write(r, proj) if b else write(r, proj)
            for c in (0, 4):
                if c:
                    v = precise_mix(state, source, weights[0])
                else:
                    v = mix.blend(
                        state.to(dtype).view(len(mid), 1, 4, -1),
                        *source[1:],
                        weights[0],
                    )
                key = a + b + c
                values[key] = read(v.to(dtype)).double()
                values[key + 8] = F.linear(v.double(), rows.double())
    return torch.stack([values[i] for i in range(16)], 1)


def trace(switch, W, idx, r, weights, rows, ids, actual, raw, pack):
    host = r["mid"]
    start = host.clone()
    start[:, idx] = switch
    change = host[:, idx].double() - start[:, idx].double()
    d = rows[1].double() - rows[0].double()
    n = 1 + weights[0].double().reshape(4, -1)
    static = d * n.mean(0)
    edits, geometry = column.edits(W, d / d.norm(), [idx], "axis")
    calibrated, geo = column.edits(W, static / static.norm(), [idx], "axis")
    work = {
        "original": W,
        "raw": edits["edit"],
        "static": calibrated["edit"],
        **{s: edits[s] for s in p.NULLS},
    }

    def state(x, w):
        return write(r, column.project(x, w))

    def read(x):
        return raw(x)[:, ids]

    clean = state(host, W)
    check(clean.equal(r["z"] + r["write"]), "live residual")
    zero = W.detach().clone()
    zero[:, idx] = 0
    check(state(start, zero).equal(state(host, zero)), "column block")
    check(column.restore(W, zero, [idx]).equal(W), "block undo")
    scores = {"host": pack(raw(actual(clean)))}
    records = {}
    for k, mat in work.items():
        left, right = state(start, mat), state(host, mat)
        before = mix.parts(left, weights)
        origin = actual(left)
        end = actual(right)
        frozen = mix.cross(before, mix.parts(right, weights), weights[0], 1)
        check(mix.blend(*before, weights[0]).equal(origin), "source")
        fac = kiwi.factors(before, weights, r)
        # Forecast the two row changes before looking at restored model scores.
        delta = torch.stack(
            [
                (kiwi.transport(row.double(), *fac) * mat[:, idx].double()).sum(1)
                * change
                for row in rows
            ],
            1,
        )
        base = F.linear(origin.double(), rows.double())
        rounded = (base + delta).to(W.dtype)
        pair = torch.stack(
            [response(x, mat, r, weights, before, rows, read) for x in (start, host)],
            dim=2,
        )
        check(
            torch.isfinite(pair).all()
            and torch.allclose(
                pair[:, 15, 1] - pair[:, 15, 0], delta, rtol=1e-10, atol=1e-10
            ),
            "reverse transport",
        )
        check(
            torch.allclose(pair[:, 8, 0], base, atol=1e-10, rtol=1e-11),
            "forecast origin",
        )
        live = F.linear(end.double(), rows.double())
        for role, h in (("source", origin), ("frozen", frozen), ("live", end)):
            z = raw(h)
            check(z.dtype == W.dtype, "native output type")
            if role != "live":
                check(
                    pair[:, 0, int(role == "frozen")].equal(z[:, ids].double()),
                    "native grid",
                )
            scores[k + "_" + role] = pack(z)

        records[k] = {
            "cube": pair.tolist(),
            "delta": delta.tolist(),
            "round": rounded.tolist(),
            "exact": pair[:, 8].to(W.dtype).tolist(),
            "live_head": live.tolist(),
        }
        # Run both endpoints again with native arithmetic and unmodified inputs.
        a, b = state(start, mat), state(host, mat)
        src = mix.parts(a, weights)
        again = mix.cross(src, mix.parts(b, weights), weights[0], 1)
        check(
            left.equal(a)
            and right.equal(b)
            and raw(actual(a)).equal(raw(origin))
            and raw(again).equal(raw(frozen))
            and raw(actual(b)).equal(raw(end)),
            "precision undo",
        )
        restored = column.restore(W, mat, [idx])
        check(
            state(host, restored).equal(clean)
            and state(start, restored).equal(state(start, W)),
            "matrix restoration",
        )
    back = start.clone()
    back[:, idx] = (back[:, idx].double() + change).to(host.dtype)
    check(
        back.equal(host) and raw(actual(state(back, W))).equal(raw(actual(clean))),
        "product undo",
    )
    return {
        "scores": scores,
        "controls": {},
        "runs": records,
        "weights": {"raw": geometry, "static": geo},
        "step": change.tolist(),
    }
