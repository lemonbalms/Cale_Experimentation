"""Construct fixed directions from synthetic calibration sums, never validation states."""

import hashlib
import json
import math

import numpy as np

from experiments.cale import pivot_agate as p
from experiments.cale import pivot_filament_fit as fit
from experiments.cale.causal_stats import check

RADIUS = 0.28009662579727285
KEYS = ("original_axis", "protected", "held", "live")


def dot(x, y):
    return math.fsum(x * y)


def norm(x):
    return math.sqrt(dot(x, x))


def unit(x):
    length = norm(x)
    check(length > 1e-9, "dependent basis")
    return x / length


def residual(x, basis):
    x = x.copy()
    for _ in range(2):
        for v in basis:
            x -= dot(x, v) * v
    return x


def span(vectors):
    basis = []
    for x in vectors:
        basis.append(unit(residual(x, basis)))
    return basis


def make_axes(means, d):
    originals = [v for row in means["clean"] for v in row]
    basis = span(originals)
    # The first four frames are the four 421 last-only, last-cue wordings.
    delta = {}
    for path in ("held", "live"):
        step = means["clean"][:4] - means[path][:4]
        delta[path] = sum(step[:, 0] - step[:, 1]) / 8
    m = d.reshape(4, 2048)
    raw = unit(unit(m[0]) + unit(m[2]))
    vectors = {"original_axis": raw}
    kept = {}
    bound = {}
    for key, x in {"protected": raw, **delta}.items():
        projected = residual(x, basis)
        vectors[key] = unit(projected)
        kept[key] = norm(projected) / norm(x)
        if key in delta:
            bound[key] = [2 * k * RADIUS * norm(projected) for k in (1, 2)]
    # The original axis is in the span of the centers and its protected projection.
    extended = basis + span([vectors[k] for k in KEYS[1:]])
    ctrl = {}
    diagnostic = {}
    for key, x in vectors.items():
        r = x.reshape(-1, 2)
        rot = np.stack((r[:, 1], -r[:, 0]), 1).flatten()
        ctrl[key] = unit(residual(rot, extended))
        leakage = max(abs(dot(y, x)) for y in originals)
        check(
            (key == "original_axis" or leakage < 1e-8)
            and max(abs(dot(ctrl[key], y)) for y in [*originals, *vectors.values()])
            < 1e-8,
            "span",
        )
        diagnostic[key] = {
            "max_abs_mean_dot": leakage,
            "expected_change": {k: 2 * RADIUS * dot(x, v) for k, v in delta.items()},
        }
    return {
        "rank": len(basis),
        "surviving_length": kept,
        "upper_bound": bound,
        "diagnostic": diagnostic,
        "vectors": {k: [vectors[k].tolist(), ctrl[k].tolist()] for k in KEYS},
    }


def main(root=p.ROOT):
    hashes = {}

    def read(name):
        raw = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    check(read("pivot-agate-inputs.json") == p.spec(), "plan")
    calibration = read("pivot-filament-calibration.json")
    check(
        calibration == fit.read(root)
        and calibration["digest"] == p.prev.ref.CALIBRATION,
        "axis",
    )
    last = read("pivot-parallax.json")
    check(
        last["spec"] == p.prev.spec()
        and abs(last["parameter"]["projection"] - RADIUS) < 1e-12,
        "old radius",
    )
    batches = []
    for j in range(3):
        name = f"pivot-421/parallax-{j}.json"
        old = read(name)
        doc = read(f"pivot-423/agate-{j}.json")
        check(
            hashes[name] == p.ARCHIVE[j] == doc["prior"] == last["hashes"][name]
            and doc["spec"] == p.spec()
            and doc["job"] == j,
            "reference",
        )
        check(
            all(
                doc[k] == old[k]
                for k in (
                    "source",
                    "weights",
                    "job",
                    "permutation_layers",
                    "undo_layers",
                )
            ),
            "trunk",
        )
        check(
            [r["index"] for r in doc["rows"]] == list(p.INDICES)
            and len(doc["fold"]) == 38
            and all(
                c == 32 and 0 <= f <= c and 158 - 64 * f <= n <= 158
                for c, n, f in doc["fold"]
            ),
            "replay",
        )
        batches.append(doc)
    inputs = [b["tokens"] for b in batches]
    check(len(set(inputs)) == 3, "workers")
    means = {
        k: sum(np.array([r[k] for r in b["rows"]], np.float64) for b in batches) / 96
        for k in ("clean", "held", "live")
    }
    check(
        all(v.shape == (16, 2, 2048) and np.isfinite(v).all() for v in means.values()),
        "endpoints",
    )
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tokens": inputs,
        "radius": RADIUS,
        **make_axes(means, np.asarray(calibration["vectors"]["BD"])),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
