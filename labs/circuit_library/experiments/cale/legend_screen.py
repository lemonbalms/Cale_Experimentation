"""Grade all 32 cells separately before any causal claim."""

import sys

import numpy as np

from experiments.cale import binding_screen as b
from experiments.cale import full, lab_plan, preflight
from experiments.cale import legend_freeze as z
from experiments.cale import legend_plan as m
from experiments.cale.causal_stats import check


def native(folder, seed, form, seal):
    rows = m.p.generate(seed)
    raw = {}
    records = []
    paths = (
        [folder / (form + ".json")]
        if seed == m.TRAIN
        else [folder / f"plain-{i}.json" for i in range(3)]
    )
    for j, path in enumerate(paths):
        data = preflight.read(path)
        records.append(lab_plan.digest(data))
        check(
            data["seed"] == seed
            and data["rows"] == lab_plan.digest(rows)
            and data["form"] == form
            and data["rules"] == lab_plan.digest(seal),
            "invalid scores",
        )
        check(
            data["input"]["prompts"] == lab_plan.digest(m.prompts(rows, form)),
            "wrong prompts",
        )
        if seed != m.TRAIN:
            check(
                lab_plan.digest(data["input"]) == seal["inputs"][str(seed)],
                "uncommitted tokens",
            )
        ids = {r["id"] for r in rows if seed == m.TRAIN or r["block"] % 3 == j}
        check(set(data["scores"]) == ids, "row IDs")
        raw.update(data["scores"])
    x = np.array([raw[r["id"]] for r in rows])
    check(x.shape == (1536, 4) and np.isfinite(x).all(), "native coverage")
    return rows, x.reshape(*b.DIMS, 4), records


def grade(folder, seed, form, seal, detail=False):
    rows, x, records = native(folder, seed, form, seal)
    f = b.features(x, b.keys(rows))
    result = b.grade_native(f, detail)
    a = result["all"]
    return {
        "hash": records,
        "minimum_margin": min(a["min_tracked"] - 36, min(a["min_pair"].values()) - 32),
        "tracked": int(f["tracked"].sum()),
        "truth": int(f["truth"].sum()),
        "ties": int(f["ties"].sum()),
        "grade": result,
    }


def select(report):
    return max(
        m.FORMATS, key=lambda k: (report[k]["minimum_margin"], report[k]["tracked"])
    )


def discover(root):
    folder = root / m.SEEDS[m.TRAIN]
    check(preflight.read(folder / "rules.json") == m.SCREEN, "rules")
    return {f: grade(folder, m.TRAIN, f, m.SCREEN) for f in m.FORMATS}


def prepare(root):
    report = discover(root)
    form = select(report)
    seal = z.seal(root, form, lab_plan.digest(report))
    for seed in m.HELD:
        folder = root / m.SEEDS[seed]
        check(
            not any(folder.glob("plain-*.json"))
            and not (folder / "rules.json").exists(),
            "already scored or locked",
        )
    d = root / m.SEEDS[m.TRAIN]
    full.dump(d / "screen.json", report)
    full.dump(d / "seal.json", {"signature": lab_plan.digest(seal)})
    for seed in m.HELD:
        folder = root / m.SEEDS[seed]
        full.dump(folder / "rules.json", seal)
        full.dump(folder / "predictions.json", z.predictions(m.p.generate(seed)))
        z.verify(root, seed)
    for k, a in report.items():
        print(
            k,
            a["tracked"],
            a["minimum_margin"],
            a["grade"]["all"]["min_tracked"],
            a["grade"]["all"]["min_pair"],
        )
    print("locked", form, lab_plan.digest(seal))


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        prepare(m.ROOT)
    elif sys.argv[1] == "verify":
        for seed in m.HELD:
            seal = z.verify(m.ROOT, seed)
            g = grade(m.ROOT / m.SEEDS[seed], seed, seal["form"], seal, True)
            print(seed, g["grade"]["all"], g["truth"])
