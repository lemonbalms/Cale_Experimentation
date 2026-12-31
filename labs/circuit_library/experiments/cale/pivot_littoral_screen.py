"""Audit the read weights against real interventions and hold out the second block."""

import hashlib
import json

import numpy as np

from experiments.cale import full, lab_plan
from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_basis as b
from experiments.cale import pivot_littoral_verify as verify
from experiments.cale import pivot_strait_report as core
from experiments.cale.causal_stats import check

SHAPES = {
    "probability": (len(b.KEYS), 2, 64),
    "value": (2, 64),
    "anchor": (2, 8),
    "single": (2, 3, 2, len(b.POSITIONS)),
}
WHOLE = p.PAIRS.index(("all", "all"))
ORIGINAL = b.KEYS.index("none")
OTHER = b.KEYS.index("all")
INDEX = {corner: t for t, corner in enumerate(p.CORNERS)}


def load(path, job, trace):
    with np.load(path, allow_pickle=False) as payload:
        check(
            set(payload.files) == set(SHAPES) | {"job", "trace", "plan"}
            and payload["job"].item() == job
            and payload["trace"].item() == trace
            and payload["plan"].item() == lab_plan.digest(b.PLAN),
            "binding",
        )
        data = {k: payload[k] for k in SHAPES}
    for k, array in data.items():
        check(
            array.shape == (p.CELLS, 64, 2, *SHAPES[k])
            and np.isfinite(array).all()
            and array.dtype == (np.float32 if k == "probability" else np.float64),
            "measurements",
        )
    return data


def original(row, entry):
    # Row order first, then head, readout stage and treatment.
    f = np.stack([row["local"][str(h)] for h in p.HEADS]).transpose(3, 0, 1, 2)
    anchors = [INDEX[q, 0, k, v] for k in p.BINARY for v in p.BINARY for q in (0, 1)]
    check(np.array_equal(f[..., anchors], entry["anchor"]), "different head or target")

    def diff(k, v):
        return f[..., INDEX[0, 0, k, v]] - f[..., INDEX[1, 0, k, v]]

    observed = np.stack(
        [
            diff(k, v) - diff(k, "none") - diff("none", v) + diff("none", "none")
            for k, v in p.PAIRS
        ],
        axis=-1,
    )
    for name, site in (("prev", 62), ("last", 63)):
        for r, role in enumerate(p.MODES):
            for e, s in enumerate((name, "no_" + name)):
                i = p.PAIRS.index(core.positions(role, s))
                ref = observed[..., WHOLE] - observed[..., i] if e else observed[..., i]
                check(
                    np.allclose(
                        entry["single"][..., r, e, site - 23], ref, rtol=0, atol=1e-10
                    ),
                    "different singleton intervention",
                )
    return observed


def compute(row, entry):
    observed = original(row, entry)
    prob = entry["probability"].astype(float)
    values = entry["value"]
    terms = b.predict(prob, values)
    check(not np.any(values[..., :23]), "early value difference")
    return {
        "observed": observed,
        "predicted": b.regions(terms),
        "components": terms[..., OTHER, :],
        "value": values,
        "single": entry["single"],
        "change": b.delta(prob)[..., OTHER, :],
        "mass": prob[..., [ORIGINAL, OTHER], :, :].reshape(64, 2, 4, 64),
    }


def conditions(rows, c):
    out = []
    for i in range(p.CELLS):
        if p.indices(i)[1] != c:
            continue
        for z in (0, 1):
            out.append(
                {
                    k: np.stack([job[i][k][z::2] for job in rows], axis=1).reshape(
                        96, *a.shape[1:]
                    )
                    for k, a in rows[0][i].items()
                }
            )
    check(len(out) == 16, "panel")
    return {k: np.stack([row[k] for row in out]) for k in out[0]}


def alignment(change, value, truth):
    """Keep the condition and sites fixed. Shift lookups by every other list."""
    check(
        change.shape == value.shape == (16, 96, 64) and truth.shape == (16, 96),
        "condition",
    )
    errors = []
    for i in range(96):
        estimate = np.einsum("bip,bip->bi", np.roll(change, i, axis=1), value)
        errors.append(float(np.abs(estimate - truth).mean()))
    return {
        "matched": errors[0],
        "otherMin": min(errors[1:]),
        "otherMedian": float(np.median(errors[1:])),
        "otherMax": max(errors[1:]),
        "lower": sum(errors[0] < x for x in errors[1:]),
    }


def profile(data, h, s):
    x = {
        k: a[:, :, h, slice(None) if k in ("change", "mass") else s]
        for k, a in data.items()
    }
    pred, observed = x["predicted"], x["observed"]
    truth = observed[..., WHOLE]
    val_only = x["single"][:, :, p.MODES.index("value"), 0]
    mean_change = x["change"].mean((0, 1))
    mean_value = x["value"].mean((0, 1))
    terms = x["components"].mean((0, 1))
    # A signed product is averaged before aggregating, preserving the covariance.
    check(
        np.allclose(x["components"], x["change"] * x["value"], atol=1e-12, rtol=0),
        "readback",
    )
    return {
        "whole": b.errors(pred[..., WHOLE], truth),
        "all": b.errors(pred, observed),
        "valueSingles": b.errors(x["components"][..., 23:], val_only),
        "alignment": alignment(x["change"], x["value"], truth),
        "mass": x["mass"].mean((0, 1)).tolist(),
        "change": mean_change.tolist(),
        "value": mean_value.tolist(),
        "terms": terms.tolist(),
        "covariance": (terms - mean_change * mean_value).tolist(),
        "effects": x["single"].mean((0, 1)).tolist(),
    }


def transfer(samples, h, s, r):
    d = [items["single"][:, :, h, s, r] for items in samples]
    pos = b.ranking(d[0])[0]
    ix = b.POSITIONS.index(pos)
    groups = []
    for c, x in enumerate(d):
        avg = x[..., ix].mean(axis=1)
        observed = samples[c]["observed"][:, :, h, s, WHOLE].mean(axis=1)
        both = (avg > 0).all(1) & (avg > observed[:, None] / 2).all(1) & (observed > 0)
        groups.append(
            {
                "byCondition": avg.tolist(),
                "whole": observed.tolist(),
                "blocks": avg.reshape(2, 8, 2).mean(1).tolist(),
                "aboveHalf": [int(a.sum()) for a in np.split(both, 2)],
            }
        )
    return {"position": pos, "groups": groups}


def run(root=p.ROOT):
    jobs, meta = verify.load(root)
    base = json.loads((root / "pivot-littoral.json").read_bytes())
    check(all(base[k] == v for k, v in meta.items()), "primary data")
    probes = {}
    rows = []
    worst = 0.0
    for j, job in enumerate(jobs):
        f = root / "pivot-658" / f"probe-{j}.npz"
        probes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        a = load(f, j, meta["hashes"][f"trace-{j}.json"])
        worst = max(
            worst, float(np.abs(a["probability"].sum(-1, dtype=float) - 1).max())
        )
        rows.append(
            [
                compute(row, {k: data[i] for k, data in a.items()})
                for i, row in enumerate(job)
            ]
        )
    panels = [conditions(rows, c) for c in range(3)]
    screens = []
    for h, head in enumerate(p.HEADS):
        for s, stage in enumerate(b.READS):
            entries = [profile(data, h, s) for data in panels]
            for c, slot in enumerate(entries):
                ref = base["summary"][c][stage][str(head)]["ci"]["whole"][1]
                check(
                    abs(slot["whole"]["observed"] - ref) < 1e-8, "same local estimand"
                )
            winners = {
                role: transfer(panels, h, s, r) for r, role in enumerate(p.MODES)
            }
            screens.append(
                {
                    "head": str(head),
                    "stage": stage,
                    "panels": entries,
                    "transfer": winners,
                }
            )
    return core.old.stable(
        {
            "plan": lab_plan.digest(b.PLAN),
            "hashes": meta["hashes"],
            "probes": probes,
            "maxMassError": worst,
            "screens": screens,
        }
    )


if __name__ == "__main__":
    full.atomic(
        p.ROOT / "pivot-littoral-screen.json",
        json.dumps(run(), sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n",
    )
