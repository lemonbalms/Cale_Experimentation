"""Require all sealed conditions and independent baseline scores before pairing."""

import numpy as np

from experiments.cale import courier_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale import lookup_report as r
from experiments.cale.causal_stats import check


def study(seed, plain=False):
    folder = p.ROOT / p.SEEDS[seed]
    check(p.verify(folder) == seed, "unsigned")
    rows = p.m.p.generate(seed)
    ids = {v["id"]: j for j, v in enumerate(rows)}
    native = np.full((len(rows), 4), np.nan)
    measurements = {}
    deviations = []
    files = {}
    sizes = {}
    coords = {}
    names = p.keys()
    for j in range(3):
        ref = preflight.read(folder / f"plain-{j}.json")
        order = [v["id"] for v in rows if v["block"] % 3 == j]
        loc = [ids[k] for k in order]
        check(
            ref["seed"] == seed
            and ref["rows"] == lab_plan.digest(rows)
            and ref["rules"] == p.SIGNED[seed]
            and lab_plan.digest(ref["input"]) == p.INPUTS[seed]
            and set(ref["scores"]) == set(order),
            "baseline",
        )
        sig = lab_plan.digest(ref)
        files[f"plain-{j}"] = sig
        native[loc] = [ref["scores"][t] for t in order]
        if plain:
            continue
        data = preflight.read(folder / f"route-{j}.json")
        check(
            data["rules"] == p.SIGNED[seed]
            and data["reference"] == sig
            and data["keys"] == names,
            "incomplete design",
        )
        logs = data["logs"]
        check(
            len(logs) == 64 and [x for b in logs for x in b["ids"]] == order, "ordering"
        )
        check(
            all(
                len(b["ids"]) == 8
                and set(b["coords"]) == set(p.SOURCES) == set(b["sizes"])
                and set(b["clamped"]) == {s + ".direct" for s in p.SOURCES}
                for b in logs
            ),
            "source coverage",
        )
        x = np.asarray(data["scores"], dtype=float)
        check(
            x.shape == (577, 512, 4)
            and np.isfinite(x).all()
            and np.array_equal(x[0], native[loc]),
            "primary replay",
        )
        for key, v in zip(names, x, strict=True):
            if key not in measurements:
                measurements[key] = np.full_like(native, np.nan)
            measurements[key][loc] = v
        for src in p.SOURCES:
            if src + ".fixed" not in measurements:
                measurements[src + ".fixed"] = np.full_like(native, np.nan)
            clamped = np.array([b["clamped"][src + ".direct"] for b in logs])
            check(
                clamped.shape == (64, 8, 4) and np.isfinite(clamped).all(),
                "fixed layout",
            )
            measurements[src + ".fixed"][loc] = clamped.reshape(512, 4)
            c = np.array([b["coords"][src] for b in logs])
            check(c.shape == (64, 8, 6) and np.isfinite(c).all(), "six positions")
            if src not in coords:
                coords[src] = np.full((1536, 6), np.nan)
            coords[src][loc] = c.reshape(512, 6)
            check(
                all(set(b["sizes"][src]) == set(p.ENDPOINTS) for b in logs),
                "size coverage",
            )
            for arm in p.ENDPOINTS:
                m = np.array([b["sizes"][src][arm] for b in logs])
                check(
                    m.shape == (64, 8) and np.isfinite(m).all() and m.min() >= 0, "size"
                )
                sizes.setdefault(src + "." + arm, []).append(m.mean())
        deviations.extend(b["error"] for b in logs)
        files[f"route-{j}"] = lab_plan.digest(data)
    check(all(0 <= v <= 1e-9 for v in deviations), "control size")
    if plain:
        measurements = {"native": native}
    check(
        np.isfinite(native).all()
        and all(np.isfinite(v).all() for v in measurements.values())
        and all(np.isfinite(v).all() for v in coords.values()),
        "incomplete rows",
    )
    summaries = {
        "max_norm_error": max(deviations, default=0),
        "hashes": files,
        "mean_size": {k: float(np.mean(sizes[k])) for k in sorted(sizes)},
    }
    return rows, measurements, coords, summaries


def gather(pair, plain=False):
    halves = [study(seed, plain) for seed in pair]
    rows = [row for group, _, _, _ in halves for row in group]
    y = tuple(
        np.concatenate(k) for k in zip(*(r.b.keys(h[0]) for h in halves), strict=True)
    )
    x = {
        k: np.concatenate([h[1][k] for h in halves]).reshape(*r.DIMS, 4)
        for k in halves[0][1]
    }
    z = {k: np.concatenate([h[2][k] for h in halves]) for k in halves[0][2]}
    check(len(rows) == len({row["id"] for row in rows}) == 3072, "cohort")
    return rows, x, y, z, [h[3] for h in halves]


def baseline(pair):
    _, x, y, _, _ = gather(pair, True)
    return r.native(r.b.features(x["native"], y))


if __name__ == "__main__":
    for tag, pair in p.COHORTS.items():
        values = baseline(pair)
        print(tag, {k: v for k, v in values.items() if k not in ("cells", "pairs")})
