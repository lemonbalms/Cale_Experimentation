"""Rebuild the signed results and independently evaluate contrasts from A-D scores."""

import json
from pathlib import Path
from statistics import mean

from experiments.cale import grid_audit as grid
from experiments.cale import lab_plan, preflight
from experiments.cale import suffix_audit as old
from experiments.cale.causal_stats import check

CURRENT = ("dose", "dosecheck", "dosepath", "pathcheck", "families", "familycheck")


def history():
    seen = grid.history()
    for key in grid.CURRENT:
        g = {tuple(sorted(r["list"])) for r in old.experiment(key).rows()}
        check(len(g) == 48 and not seen & g, "previous lists")
        seen.update(g)
    check(len(seen) == 3120, "previous count")
    return seen


def reconstruct(rows, z):
    # Index each row by literal list endpoints and option labels. No array reshaping.
    lookup = {}
    for r in rows:
        y = r["list"]
        tag = ("L" if r["left"] else "R") + str(r["k"])
        i, j = (r["options"].index(y[t]) for t in (-1, 0))
        lookup[r["block"], r["style"] // 2, tag, r["suffix"]] = {
            k: v[r["id"]][i] - v[r["id"]][j] for k, v in z.items()
        }
    check(len(lookup) == 768, "missing input")
    return lookup


def single(x, metric, k, ref, e, s):
    def slot(b, q):
        vals = x[b, e, q, s]
        d = vals[k] - vals[ref]
        return d

    if metric.endswith("_D"):
        return mean(slot(b, "L1") - slot(b, "L4") for b in range(48))
    return mean(slot(b, "R1") for b in range(48))


def contrast(x, metric, arm, reference, e, origin):
    def half(sign):
        a = arm + "_" + sign
        ref = "base" if reference == "base" else reference + "_" + sign
        return mean(
            single(x, metric, a, ref, e, s)
            for s in ([origin] if origin < 2 else [0, 1])
        )

    return (half("plus") + (1 if metric.startswith("even") else -1) * half("minus")) / 2


def verify(x, rec, index, m):
    for o, origin in enumerate(("from", "starting", "balanced")):
        for e, end in enumerate(("find", "choose")):
            if index < 100:
                for name, v in rec["views"][origin][end]["levels"].items():
                    for metric, obs in v["raw"].items():
                        expected = contrast(x, metric, name, "base", e, o)
                        check(abs(expected - obs["ci"][1]) < 1e-9, "dose response")
            else:
                for metric, t in rec["cells"][origin][end].items():
                    comparisons = (
                        {
                            "send": (m.LEAD, "base", 1),
                            "via": ("via", "base", 1),
                            "cut_loss": ("cut", m.LEAD, -1),
                            "removal": ("removed", "via", -1),
                        }
                        if index <= 101
                        else {
                            "source": (m.LEAD, "base", 1),
                            "via": ("via", "base", 1),
                            **{k: (k, "via", -1) for k in ("attn", "moe", "both")},
                        }
                    )
                    for key, (arm, bg, sign) in comparisons.items():
                        v = sign * contrast(x, metric, arm, bg, e, o)
                        observed = t["stages" if index <= 101 else "tests"][key][
                            "tests"
                        ]["effect"]["ci"][1]
                        check(abs(v - observed) < 1e-9, "route readout")


def audit(root, keys=CURRENT):
    seen = history()
    result = {}
    total = 0
    for idx, key in enumerate(keys, 98):
        module = old.experiment(key)
        path = root / module.NAME
        check(module.NAME == f"{key}-{idx}", "index")
        rows = module.rows()
        old.check_rows(rows, key)
        g = {tuple(sorted(r["list"])) for r in rows}
        check(len(g) == 48 and not seen & g, "overlap")
        seen.update(g)
        rep = old.experiment(key + "_report").report(path)
        check(rep == preflight.read(path / "report.json"), "changed report")
        _, z = old.gate.read_trials(path, module, rep["rules"])
        grid.verify_positions(old.counts(rows, z, key), rep["positions"])
        verify(
            reconstruct(rows, z), rep, idx, old.experiment(keys[2 * ((idx - 98) // 2)])
        )
        total += len(module.ARMS) * len(rows)
        result[module.NAME] = {
            "rows": len(rows),
            "arms": len(module.ARMS),
            "lists": lab_plan.digest(sorted(g)),
            "report": lab_plan.digest(rep),
            "worst_control": rep["worst"],
        }
    return {"disjoint_since_36": len(seen), "score_vectors": total, "trials": result}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
