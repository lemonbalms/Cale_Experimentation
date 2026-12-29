"""Reconstruct list-level contrasts from individual answer columns and verify bounds."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_glyph_report as rep
from experiments.cale import lab_plan, preflight, region_audit
from experiments.cale import normswap_audit as prev
from experiments.cale.causal_stats import check

CURRENT = (rep.g, rep.rg)


def history():
    seen = prev.history()
    for k in prev.CURRENT:
        region_audit.include(seen, prev.r.experiment(k).rows())
    check(len(seen) == 4896, "history")
    return seen


def contrast(raw, rows):
    out = {}
    choice = {}
    for k, v in raw.items():
        sent = []
        win = []
        for i, r in enumerate(rows):
            vals = v[r["id"]]
            hi = max(vals)
            ix = vals.index(hi) if vals.count(hi) == 1 else 4
            win.append(ix)
            terms = []
            for opt in (r["options"], rows[i ^ 2]["options"]):
                s, e = [opt.index(r["list"][idx]) for idx in (0, -1)]
                terms.append((vals[e] - vals[s], int(ix == e) - int(ix == s)))
            sent.append(terms)
        out[k] = np.array(sent).reshape(*rep.DIMS, 2, 2)
        choice[k] = np.array(win).reshape(rep.DIMS)
    return out, choice


def rebuild(v, k, p):
    if k == "native":
        x = v["base"][..., 0, :]
        return (x[..., 1, :] - x[..., 0, :])[..., None, :]
    reverse = k == "cut" or k in (
        "r" + term
        for term in (*p.SPLITS, "letter", "number", "donor", *(t[0] for t in p.PAIRS))
    )
    tag = "r" if reverse and k != "cut" else ""
    src = "via" if reverse else "base"
    op = k[len(tag) :]
    pieces = []
    for suffix in ("", "_rot1", "_rot2"):

        def piece(name, suffix=suffix):
            key = tag + ("cross" if name == "donor" else name) + suffix
            return (v[key] - v[src])[..., int(name == "donor"), :]

        if op == "letter":
            delta = piece("donor") - piece("cross")
        elif op == "number":
            delta = piece("cross") - piece("donor")
        elif "_" in op:
            a, b = op.split("_")
            delta = piece(a) - piece(b)
        else:
            delta = piece(op)
        delta = delta.copy()
        delta[..., 0 if reverse else 1, :] *= -1
        pieces.append(delta)
    return np.stack(
        [pieces[0], pieces[0] - abs(pieces[1]), pieces[0] - abs(pieces[2])], axis=-2
    )


def verify_stats(v, tests, p):
    bounds = []
    for k in p.TESTS:
        values = rebuild(v, k, p)
        for j, t in enumerate(tests):
            for col, key in enumerate(("score", "choice")):
                obs = values[:, j, ..., col].reshape(48, -1)
                record = t[key][k]
                intervals = np.asarray(record["bounds"])
                panels = np.array([np.mean(obs[:24], 0), np.mean(obs[24:], 0)])
                check(
                    np.allclose(intervals[:, 1], obs.mean(0), atol=1e-10, rtol=0)
                    and np.allclose(record["panels"], panels, atol=1e-10, rtol=0),
                    "mean",
                )
                check(
                    record["min_lower"] == intervals[:, 0].min()
                    and record["min_mean"] == obs.mean(0).min(),
                    "minimum",
                )
                passes = bool((panels > 0).all() and record["min_lower"] > 0)
                check(passes == record["pass"], "grade")
                bounds.extend(
                    ({"ci": a}, b) for a, b in zip(record["bounds"], obs.T, strict=True)
                )
    # Same paired lists, independent multinomial counts and partition/interpolation.
    region_audit.verify_bounds(bounds, p.MULTIPLICITY)
    return len(bounds)


def confirm(w, rows, t, j, p):
    for name, answers in w.items():
        hist = np.asarray(t["counts"][name]["letter_histogram"])
        check(
            np.array_equal(hist, np.bincount(answers[:, j].ravel(), minlength=5)),
            "answer histogram",
        )
        correct = np.zeros((2, 2, 2), int)
        first = 0
        for row, ix in zip(rows, answers.ravel(), strict=True):
            if row["frame"] == p.FRAMES[j] and ix != 4:
                value = row["options"][ix]
                first += int(value == row["list"][0])
                correct[row["ending"], row["layout"], row["suffix"]] += int(
                    value == row["list"][-1]
                )
        rec = t["counts"][name]
        check(
            rec["correct"] == correct.tolist()
            and rec["last"] == correct.sum()
            and rec["first"] == first
            and rec["tie"] == hist[4],
            "counts",
        )
    strict = {}
    for k in p.EDITS:
        back = k == "cut" or k in ["r" + a for a in p.SPLITS]
        start = "via" if back else "base"
        result = []
        for i, a in enumerate(w["base"][:, j]):
            source = a[..., ::-1] if back else a
            dest = source[..., ::-1]
            if (a == 4).any() or (a[..., 0] == a[..., 1]).any():
                continue
            if np.array_equal(w[k][i, j], dest) and all(
                np.array_equal(w[x][i, j], source)
                for x in (start, k + "_rot1", k + "_rot2")
            ):
                result.append(i + 1)
        strict[k] = result
    check(strict == t["strict"], "strict")
    yes = {k for k in p.TESTS if t["score"][k]["pass"] and t["choice"][k]["pass"]}
    check(sorted(yes) == t["passes"], "passes")
    for name, keys in p.LOCAL.items():
        expected = "native" in yes and all(
            tag + k in yes for tag in ("", "r") for k in ("carry", *keys)
        )
        check(expected == t["local"][name], "branch")
    for name in p.PATHS:
        terms = ("via", "last", "cut", "carry", "rcarry", name, "r" + name)
        common = [i for i in range(1, 49) if all(i in strict[k] for k in terms)]
        whole = [i for i in common if i in strict["all"]]
        path = bool(
            t["local"][name]
            and all(k in yes for k in (*terms, "all"))
            and common
            and common[0] <= 24 < common[-1]
        )
        full = bool(path and whole and whole[0] <= 24 < whole[-1])
        check(
            t["paths"][name]
            == {"common": common, "with_all": whole, "path": path, "full": full},
            "path",
        )


def compare(w, j, p):
    result = {}
    for prefix, start in (("", "base"), ("r", "via")):
        initial = w[start][:, j]
        full = w[prefix + "carry"][:, j]
        moved = (initial != full) & (initial != 4) & (full != 4)
        count = {"moved": int(moved.sum()), "same": int((initial == full).sum())}
        for term in p.SPLITS:
            x = w[prefix + term][:, j]
            count[term] = [
                int((moved & (x == full)).sum()),
                int((moved & (x == initial)).sum()),
                int((moved & (x == 4)).sum()),
            ]
        # Cases where the two same-task carry runs name the same number under different letters.
        donor = full[:, :, ::-1, :]
        shift = np.array([1, -1]).reshape(1, 1, 2, 1)
        conflict = (full != 4) & (donor != 4) & (donor == (full + shift) % 4)
        switched = conflict & moved

        def conflict_counts(y, prefix=prefix, donor=donor, full=full):
            x = w[prefix + "cross"][:, j]
            return [
                int(y.sum()),
                int((y & (x == donor)).sum()),
                int((y & (x == full)).sum()),
                int((y & (x == 4)).sum()),
            ]

        count["conflict"] = conflict_counts(conflict)
        count["conflict_moved"] = conflict_counts(switched)
        count["both_new"] = conflict_counts(switched & (initial != donor))
        result[start] = count
    return result


def audit(
    root,
    current=CURRENT,
    p=rep.g,
    seen=None,
    compare_fn=compare,
    geometry_fn=rep.geometry,
):
    if seen is None:
        seen = history()
    out = {}
    total = 0
    for m in current:
        folder = root / m.NAME
        rows = m.rows()
        digest = region_audit.include(seen, rows)
        doc = preflight.read(folder / "report.json")
        check(
            doc["rules"]
            == lab_plan.digest(m.contract())
            == lab_plan.digest(preflight.read(folder / "rules.json")),
            "frozen",
        )
        raw = {k: {} for k in m.ARMS}
        parts = []
        for i in range(3):
            part = preflight.read(folder / f"part-{i}.json")
            check(
                part["rules"] == doc["rules"]
                and lab_plan.digest(part) == doc["raw"][i],
                "raw",
            )
            parts.append(part)
            for k, v in part["scores"].items():
                check(len(v) == 256 and not set(raw[k]) & set(v), "rows")
                raw[k].update(v)
        check(geometry_fn(rows, parts, p) == doc["geometry"], "geometry")
        for a, b in m.RULES["restore"]:
            check(raw[a] == raw[b], "replay")
        v, w = contrast(raw, rows)
        total += len(m.ARMS) * len(rows)
        n = verify_stats(v, doc["tests"], p)
        for j, t in enumerate(doc["tests"]):
            confirm(w, rows, t, j, p)
        out[m.NAME] = {
            "lists": digest,
            "intervals": n,
            "report": lab_plan.digest(doc),
            "cases": [compare_fn(w, j, p) for j in range(2)],
        }
    trials = [preflight.read(root / m.NAME / "report.json")["tests"] for m in current]
    replication = []
    for pair in zip(*trials, strict=True):
        replication.append(
            {
                "both": sorted(set.intersection(*(set(t["passes"]) for t in pair))),
                "local": [k for k in p.LOCAL if all(t["local"][k] for t in pair)],
                "path": [
                    k for k in p.PATHS if all(t["paths"][k]["path"] for t in pair)
                ],
                "full": [
                    k for k in p.PATHS if all(t["paths"][k]["full"] for t in pair)
                ],
            }
        )
    return {
        "vectors": total,
        "disjoint_since_36": len(seen),
        "trials": out,
        "replication": replication,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
