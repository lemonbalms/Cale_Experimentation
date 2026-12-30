"""Validate compressed readouts and ordered residual-edge evidence."""

import hashlib
import json
from unittest.mock import patch

import numpy as np

from experiments.cale import pivot_alder_data as prior
from experiments.cale import pivot_grove_data as grove
from experiments.cale import pivot_larch as p
from experiments.cale.causal_stats import check

d = prior.d
NAMES = p.NAMES + p.MIXES + p.NULLS


def validate(row, i):
    d.validate({k: v for k, v in row.items() if k != "edges"}, i)
    check(tuple(row["edges"]) == p.SOURCES, "source order")
    first = None
    for part in row["edges"].values():
        check(
            set(part) == {"scores", "routes", "rotations"}
            and tuple(part["scores"]) == NAMES
            and len(part["routes"]) == 4
            and tuple(part["rotations"]) == ("1", "2", "3"),
            "complete crossings",
        )
        arr = prior.compact(list(part["scores"].values()), len(NAMES))
        prior.verify_endpoint(arr[0], row["readout"][p.NATIVE]["native"])
        native = (part["scores"]["z0.m0"], part["routes"][0])
        if first is None:
            first = native
        check(first == native, "native routes and decoder")
        for entry in part["routes"]:
            check(set(entry) == {"ids", "weights"}, "routing fields")
            ids = d.numbers(entry["ids"], (64, 8), True)
            weights = d.numbers(entry["weights"], (64, 8), True)
            check(
                (ids < 256).all()
                and (ids == ids.astype(int)).all()
                and (np.diff(np.sort(ids, axis=-1)) > 0).all()
                and (weights.sum(1) > 0).all(),
                "expert routes",
            )
        for z in part["rotations"].values():
            d.r.validate_gram(z, (64,))


def load(root=p.ROOT):
    jobs, meta = prior.intake.load(root, p, "larch", 461, validate)
    reference = json.loads((root / "pivot-alder.json").read_bytes())
    info = jobs[0][0]["calibration"]
    raw = (json.dumps(info, indent=2) + "\n").encode()
    check(
        hashlib.sha256(raw).hexdigest() == p.CAL
        and info == reference["meta"][0]["calibration"],
        "locked intervention",
    )
    weights, _, _ = p.old.old.old.old.old.selection(root)
    check(
        all(
            row["calibration"] == info and row["restored"] == weights
            for job in jobs
            for row in job
        ),
        "identical weights",
    )
    for batch in reference["meta"]:
        check(set(batch["tokens"]).isdisjoint(meta["tokens"]), "distinct inputs")
    for j, h in enumerate(info["archive"]):
        name = f"pivot-449/aspen-{j}.json"
        source = (root / name).read_bytes()
        check(
            hashlib.sha256(source).hexdigest() == h
            and json.loads(source)["tokens"] not in meta["tokens"],
            "prior archive",
        )
        meta["hashes"][name] = h
    meta["hashes"]["pivot-alder.json"] = p.REFERENCE
    return jobs, {
        **meta,
        "calibration": info,
        "weights": weights,
        "geometry": d.geometry(info),
        "spec": p.spec(),
    }


def align(jobs, i):
    # Building the new held-out set uses the previous pairing function.
    # Resolve it before temporarily selecting the new panel in the old reader.
    pairs = p.pairs()
    with patch.object(d.p, "pairs", lambda: pairs):
        frame = d.align(jobs, i)
    panel = i // 8
    items = pairs[panel * 96 : panel * 96 + 96]
    flip = [x[-1] != p.PANELS[panel][0] for x, _ in items]
    start = np.array([ord(x[0]) - 33 for x, _ in items])

    def read(k, fn):
        pieces = []
        for job in jobs:
            values = np.asarray(fn(job[i]["edges"][k]))
            pieces.append(values.reshape(32, 2, *values.shape[1:]))
        y = d.r.base.order(pieces)
        y[flip] = y[flip, ::-1]
        return y

    frame["edges"] = {}
    for k in p.SOURCES:
        grid = read(k, lambda v: np.stack(list(v["scores"].values()), axis=1))
        if panel == 2:
            check(
                (
                    grid[..., 4]
                    == np.take_along_axis(
                        grid, (start - 32)[:, None, None, None], axis=3
                    )[..., 0]
                ).all(),
                "first letter",
            )

        def routes(q, k=k):
            return tuple(
                read(k, lambda v, f=f: v["routes"][q][f]) for f in ("ids", "weights")
            )

        base = routes(0)
        frame["edges"][k] = {
            "scores": grid,
            "routes": {str(q): grove.route(base, routes(q)) for q in (1, 2, 3)},
            "controls": {
                str(q): d.r.turns(read(k, lambda v, q=q: v["rotations"][str(q)]))
                for q in (1, 2, 3)
            },
        }
    return frame
