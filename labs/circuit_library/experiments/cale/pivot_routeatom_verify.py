"""Check the full previous anchor and every null single-slot intervention."""

import json

import numpy as np

from experiments.cale import pivot_routeatom as p
from experiments.cale import pivot_routesplit_verify as prior
from experiments.cale.causal_stats import check


def slots(routes):
    """Return a mask of source ranks whose expert is absent from the target."""
    wanted = routes["heads"][..., 0]
    return np.concatenate(
        [~(routes[k][..., 0, None] == wanted[..., None, :]).any(-1) for k in p.TERMS],
        axis=-1,
    )


def confirm(bank, routes):
    touched = slots(routes)
    counts = touched.sum(-1)

    def same(k, other, rows):
        check(np.array_equal(bank[k][rows], bank[other][rows]), f"identity {k} {other}")

    equal = np.ones_like(counts, dtype=bool)
    same("heads.weights", "restored", equal)
    same("member", "heads.weights", counts == 0)
    same("order", "heads.fixed", counts == 0)
    # Alternative pairing changes only terms with multiple substitutions.
    unique = (touched.reshape(*counts.shape, 4, 8).sum(-1) <= 1).all(-1)
    same("member", "altMember", unique)
    same("order", "altOrder", unique)
    for j, slot in enumerate(p.SLOTS):
        active = touched[..., j]
        for key, before, after in (
            ("one.", "heads.weights", "member"),
            ("omit.", "member", "heads.weights"),
        ):
            same(key + slot, before, ~active)
            same(key + slot, after, active & (counts == 1))
    return touched


def collect(root):
    ref = json.loads((root / "pivot-routesplit.json").read_bytes())
    check(ref["columns"] == prior.COLUMNS and ref["spec"] == p.prev.spec(), "reference")
    jobs, hashes, routers = zip(
        *(
            prior.shard(
                root,
                j,
                ref,
                p=p,
                number=816,
                tag="routeatom",
                parent=811,
                same_anchor=True,
            )
            for j in range(3)
        ),
        strict=True,
    )
    check(p.ROWS == p.prev.ROWS and p.ARMS[: len(p.prev.ARMS)] == p.prev.ARMS, "layout")
    data, controls = prior.order(jobs)
    routing, ctrl = prior.order(routers)
    check(
        data.shape == (9, 142, 768, 14) and controls.shape == (6, 142, 192, 14),
        "cohorts",
    )

    def verify(rows, paths):
        return confirm(
            dict(zip(p.ARMS, rows.swapaxes(0, 1), strict=True)),
            dict(zip(prior.KEYS, paths.swapaxes(0, 1), strict=True)),
        )

    touched = verify(data, routing)
    verify(controls, ctrl)
    return (
        data,
        controls,
        touched,
        {
            "spec": p.spec(),
            "archive": ref["archive"],
            "columns": prior.COLUMNS,
            "hashes": list(hashes),
            "references": ref["hashes"],
        },
    )
