"""Independent replay of the 222/223 endpoints and the cross-list vector contrasts."""

import json

import numpy as np

from experiments.cale import bank_data as data
from experiments.cale import bank_transfer as p
from experiments.cale import hinge_report as hinge
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength
from experiments.cale.spacing_data import tests


def mapped(z):
    s = z.copy()
    s["lu"] = s["delta"]
    for arm in p.old.PATH:
        s[arm] = z["d." + arm]
    return s


def predictions(z, y):
    old = {k: strength(v, y[:, 0]) for k, v in z.items()}
    new = {k: strength(v, y[:, 1]) for k, v in z.items()}
    terms = {}
    for metric in ("margin", "choice"):
        for a, b, target in (("same", "other", old), ("other", "same", new)):
            terms[f"copy.{metric}.{a}"] = target[a][metric]
            terms[f"copy.{metric}.{a}_vs_{b}"] = target[a][metric] - target[b][metric]
        terms[f"add.{metric}.source"] = old["l"][metric]
        terms[f"add.{metric}.target"] = new["delta"][metric]
        for k in ("l", "minus", "drot0", "drot1"):
            terms[f"add.{metric}.vs_{k}"] = new["delta"][metric] - new[k][metric]
    terms.update(
        {
            k: v
            for k, v in hinge.paired(mapped(z), y).items()
            if k.startswith(("block.", "keep."))
        }
    )
    return terms


def cross(z, y, log, local_pass):
    alt = mapped(z)
    check(
        np.array_equal(alt["u.rescue"], z["delta"])
        and np.array_equal(alt["u.revert"], z["l"]),
        "delta restore",
    )
    diag = hinge.diagnostics(log, False)
    stats = tests(predictions(z, y))
    passed = {
        k: all(v["pass"] for name, v in stats.items() if name.startswith(k + "."))
        for k in ("copy", "add", "block", "keep")
    }
    add = passed["add"] and diag["edit"]["passed"]
    path = (
        local_pass
        and add
        and all(passed[k] and diag[k]["passed"] for k in ("block", "keep"))
    )
    copies = (strength(z["same"], y[:, 0])["choice"] > 0) & (
        strength(z["other"], y[:, 1])["choice"] > 0
    )
    return {
        "tests": stats,
        "components": passed,
        "diagnostics": diag,
        "both_copies": int(copies.sum()),
        "joint": hinge.joint(alt, y),
        "copy": passed["copy"],
        "add": add,
        "path": path,
    }


def describe(z, y, cosine):
    """Post hoc after 222a. Never feed these summaries into the decision."""
    correct = np.logical_and.reduce(
        [strength(z[str(i)], y[:, i])["choice"] > 0 for i in (0, 1, 12, 13)]
    )
    old = strength(z["same"], y[:, 0])["choice"] > 0
    new = strength(z["other"], y[:, 1])["choice"] > 0
    changed = strength(z["delta"], y[:, 1])["choice"] > 0
    letters = np.array(list("ABCD"))[y[:, :2]]
    pairs = {}
    for a, b in np.unique(letters, axis=0):
        keep = (letters[:, 0] == a) & (letters[:, 1] == b)
        check(int(keep.sum()) == 16, "letter balance")
        pairs[str(a + b)] = {
            "n": int(keep.sum()),
            "mean_cosine": round(float(cosine[keep].mean()), 7),
            "new_after_add": int(changed[keep].sum()),
            "both_copies": int((old & new & keep).sum()),
        }
    return {
        "four_originals_correct": int(correct.sum()),
        "both_copies_given_correct": int((old & new & correct).sum()),
        "new_after_add_given_correct": int((changed & correct).sum()),
        "letters": pairs,
    }


def assess(rows, y, z, original):
    check(
        all(np.array_equal(z[str(i)], original[str(i)]) for i in p.ROWS),
        "native scores",
    )
    check(
        np.array_equal(z["suffix"], z["1"]) and np.array_equal(z["neutral"], z["2"]),
        "suffix replay",
    )
    check(all(not any(r["prefix"]) for r in rows), "prefix dependency")
    logs = [r["checks"] for r in rows]
    cosine = np.array([r["cosine"] for r in logs])
    check(
        cosine.shape == (96,)
        and np.isfinite(cosine).all()
        and np.max(abs(cosine)) <= 1.00000001,
        "cosine",
    )
    for item in logs:
        for tag in ("local", "cross"):
            check(
                item[tag]["prefix23"] == [0, 0] and item[tag]["outside24"][0] == 0,
                "changed earlier position",
            )
    local_names = [*map(str, p.old.ROWS), *p.old.SITE, *p.old.PATH, *p.old.AUX]
    local = hinge.assess(
        {k: z[k] for k in local_names}, y, [v["local"] for v in logs], original, "solo"
    )
    transferred = cross(z, y, [v["cross"] for v in logs], local["path"])
    transferred["counts"] = hinge.summary({k: z[k] for k in p.EXTRA}, y)
    transferred["cosine"] = {
        "mean": float(cosine.mean()),
        "min": float(cosine.min()),
        "max": float(cosine.max()),
    }
    return {
        "local": local,
        "transport": transferred,
        "exploratory": describe(z, y, cosine),
    }


def main(root):
    gate = data.main(root)
    check(
        gate["eligible"] and preflight.read(p.ROOT / "bank-native.json") == gate, "gate"
    )
    original, _ = data.load(root, "base")
    changed, hashes = data.load(root, "edit")
    results = {}
    for g in p.COHORTS:
        _, _, ref = data.group(original, g)
        results[g] = assess(*data.group(changed, g), ref)
    decision = {
        name: all(v[k][field] for v in results.values())
        for name, k, field in (
            ("local_site", "local", "site"),
            ("local_path", "local", "path"),
            ("cross_copy", "transport", "copy"),
            ("cross_add", "transport", "add"),
            ("cross_path", "transport", "path"),
        )
    }
    return {
        "gate": lab_plan.digest(gate),
        "hashes": hashes,
        "decision": decision,
        "groups": results,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
