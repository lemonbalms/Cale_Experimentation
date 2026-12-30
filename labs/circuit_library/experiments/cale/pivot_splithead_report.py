"""Audit held-out head effects on the two inputs to channel 241."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_prism_report as survey
from experiments.cale import pivot_splithead as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = survey.r
f = survey.port.f
MODES = ("insert", "repair")
KEYS = ("gate", "up", "both")
CONTROLLED = tuple(k for k in p.ARMS if k in p.SITES or "." in k)
LOCAL = tuple(f"{m}.{k}" for m in MODES for k in p.COLUMNS)
MIRRORS = tuple(f"{m}.{k}" for m in MODES for k in KEYS)


def validate(row):
    arms = row["arms"]
    check(set(arms) == set(p.ARMS) and arms["clean"] == arms["undo"], "arm coverage")
    check(
        set(row["geometry"]) == {k for k in CONTROLLED if "." in k}, "source geometry"
    )
    for k, rec in row["geometry"].items():
        d, n, dot = r.numbers(rec, (64, 3)).T
        check(
            d.min() > 0 and n.min() > 0 and (abs(dot) <= d * n + 1e-10).all(),
            "source norm",
        )
        site = k.split(".")[0]
        check(
            [v[0] for v in rec] == [v[0] for v in row["geometry"][site + ".positive"]],
            "source match",
        )
    ref = r.numbers(arms["clean"]["response"], (64, 3, 3))
    check(not ref[..., 1:].any() and np.array_equal(ref[::2], ref[1::2]), "reference")
    for name, item in arms.items():
        r.screen.validate(item["scores"])
        sq, dot, norm = r.numbers(item["response"], (64, 3, 3)).transpose(2, 0, 1)
        check(
            np.array_equal(sq, ref[:, :, 0])
            and sq.min() >= 0
            and norm.min() >= 0
            and np.allclose(dot**2, sq * norm, atol=0, rtol=1e-6),
            "paired factor",
        )
        if name not in CONTROLLED:
            continue
        check(
            set(item["local"]) == set(LOCAL) and set(item["mirror"]) == set(MIRRORS),
            "local coverage",
        )
        for scores in item["local"].values():
            r.screen.validate(scores)
        for key in MIRRORS:
            energy, inner = r.numbers(item["mirror"][key], (64, 2)).T
            check((energy >= abs(inner)).all(), "reflection")
            base = arms["clean"] if key.startswith("insert") else item
            for variant in (key, key + "_mirror"):
                for field, v in base["scores"].items():
                    check(
                        np.array_equal(
                            np.array(v)[energy == 0],
                            np.array(item["local"][variant][field])[energy == 0],
                        ),
                        "stationary output",
                    )


def load(root):
    check(preflight.read(root / "pivot-splithead-inputs.json") == p.spec(), "manifest")
    hashes = {}
    prior = r.screen.raw.read(root / "pivot-prism.json", hashes)
    hashes["pivot-prism.json"] = hashes.pop(root.name + "/pivot-prism.json")
    check(
        prior == survey.main(root) and prior["selected"] == p.CHOICE, "frozen selection"
    )
    jobs = []
    hashes.update(prior["hashes"])
    for j in range(3):
        job = r.screen.raw.read(root / f"pivot-389/splithead-{j}.json", hashes)
        src = preflight.read(root / f"pivot-386/port-{j}.json")
        check(
            job["prior"] == hashes["pivot-prism.json"]
            and job["spec"] == p.spec()
            and job["job"] == j
            and job["weights"] == src["weights"]
            and job["source"] == src["source"]
            and job["permutation_layers"] == 40
            and job["undo_layers"] == 2
            and len(job["rows"]) == 6
            and r.digest(job["tokens"]),
            "worker",
        )
        for row in job["rows"]:
            validate(row)
        jobs.append(job["rows"])
    return jobs, hashes


def cell(jobs, i, frame, *, pairs=None, frames=p.FRAMES):
    panel = p.PANELS[i]
    words = (p.pairs() if pairs is None else pairs)[i * 96 : (i + 1) * 96]
    flip = np.array([x[-1] != "J" for x, _ in words])
    rows = [job[len(frames) * i + frames.index(frame)] for job in jobs]

    def col(get):
        arr = np.asarray([get(row) for row in rows])
        v = arr.reshape(3, 32, 2, -1).transpose(1, 0, 2, 3).reshape(96, 2, -1)
        v[flip] = v[flip, ::-1]
        return v

    target = np.array(
        [
            [ord(x[0]) - 65] * 2
            if frame.split("_")[-1] == "first"
            else [9, ord(panel[1]) - 65]
            for x, _ in words
        ]
    )
    lead, diff, win, tie = {}, {}, {}, {}
    scores = list(p.ARMS) + [a + ":" + k for a in CONTROLLED for k in LOCAL]
    for label in scores:

        def read(field, key=label):
            arm, _, local = key.partition(":")

            def get(row):
                entry = row["arms"][arm]
                data = entry["local"][local] if local else entry["scores"]
                return data[field]

            return col(get)

        letters, ids, values = read("letters"), read("top"), read("values")
        requested = np.take_along_axis(letters, target[..., None], axis=-1)[..., 0]
        correct = ids[..., 0] == target + 32
        lead[label] = requested - np.where(correct, values[..., 1], values[..., 0])
        diff[label] = letters[..., 9] - letters[..., ord(panel[1]) - 65]
        tie[label] = values[..., 0] == values[..., 1]
        win[label] = correct & ~tie[label]
        check(np.array_equal(lead[label] > 0, win[label]), "strict wins")

    motion = {
        a: col(lambda row, k=a: row["arms"][k]["response"]).reshape(96, 2, 3, 3)
        for a in p.ARMS
    }
    geometry = {}
    for source in rows[0]["geometry"]:
        d, n, dot = col(lambda row, k=source: row["geometry"][k]).reshape(-1, 3).T
        error = float(abs(n / d - 1).max())
        angle = float(abs(dot / (d * n)).max())
        geometry[source] = {
            "error": error,
            "cosine": angle,
            "valid": max(angle, error) <= 0.03,
        }
    mirrors = {
        a + ":" + k: col(lambda row, s=a, t=k: row["arms"][s]["mirror"][t])
        for a in CONTROLLED
        for k in MIRRORS
    }
    endings = {}
    for j, letter in enumerate(panel):
        totals = win["clean"][:, j].reshape(4, 24).sum(1)
        avg = lead["clean"][:, j].reshape(4, 24).mean(1)
        summary = {}
        for label in scores:
            base = label.partition(":")[0] if ":repair." in label else "clean"
            summary[label] = {
                "wins": int(win[label][:, j].sum()),
                "ties": int(tie[label][:, j].sum()),
                "lost": int((win[base][:, j] & ~win[label][:, j]).sum()),
                "gained": int((~win[base][:, j] & win[label][:, j]).sum()),
                "lead": float(lead[label][:, j].mean()),
                "lead_shift": float((lead[label] - lead[base])[:, j].mean()),
                "diff_shift": float((diff[label] - diff[base])[:, j].mean()),
            }
        ratio = {}
        for k, x in motion.items():
            sq, dot, _ = x[:, j].sum(0).T
            check(sq.min() > 0, "nonconstant factors")
            ratio[k] = dict(zip(p.FACTORS, (dot / sq).tolist(), strict=True))
        mirror = {}
        for k, x in mirrors.items():
            sq, dot = x[:, j].sum(0)
            mirror[k] = {
                "cosine": float(dot / sq) if sq > 0 else None,
                "valid": bool(sq > 0 and abs(dot / sq) <= 0.20),
                "stationary": int((x[:, j, 0] == 0).sum()),
            }
        endings[letter] = {
            "eligible": bool(
                totals.sum() >= 80 and totals.min() >= 17 and avg.min() > 0
            ),
            "blocks": totals.tolist(),
            "leads": avg.tolist(),
            "outcomes": summary,
            "ratio": ratio,
            "mirror": mirror,
        }
    report = {
        "endings": endings,
        "geometry": geometry,
        "eligible": all(rec["eligible"] for rec in endings.values()),
    }
    return report, {"lead": lead, "diff": diff}, win, motion


def strict(wins, site, mode):
    def events(k):
        base = wins[k if mode == "repair" else "clean"][:, 0]
        other = wins[k if mode == "total" else k + ":" + mode + ".gate"][:, 0]
        if mode == "repair":
            return ~base, ~other
        return base, other

    def sign(x, y):
        v = f.duet.sign(x, y)
        v["pass"] = v["p"] < 0.025 / p.FAMILY
        return v

    a, b = events(site)
    out = {"own": sign(a, b)}
    for direction in p.SIGNS:
        c, d = events(site + "." + direction)
        pool = a & c
        out[direction] = dict(sign(pool & ~b, pool & ~d), eligible=int(pool.sum()))
    return out


def effect(measure, source, mode, key):
    if mode == "total":
        return measure["clean"][:, 0] - measure[source][:, 0]
    score = measure[source + ":" + mode + "." + key][:, 0]
    if mode == "repair":
        return score - measure[source][:, 0]
    return measure["clean"][:, 0] - score


def analyze(current, first):
    rec, scores, wins, changes = current
    terms = {}
    requirements = defaultdict(list)
    signs = {}
    criteria = {}

    def add(tag, name, x):
        key = tag + "." + name + ".margin"
        check(key not in terms, "unique comparison")
        terms[key] = (x, 0)
        requirements[tag].append(key)

    def source_ok(report, site):
        return all(report["geometry"][site + "." + s]["valid"] for s in p.SIGNS)

    def mirrors_ok(report, site, key):
        return all(
            report["endings"]["J"]["mirror"][site + ":" + mode + "." + key]["valid"]
            for mode in MODES
        )

    for site in p.SITES:
        controls = [site + "." + s for s in p.SIGNS]
        signs[site] = {mode: strict(wins, site, mode) for mode in ("total", *MODES)}
        base_ok = rec["eligible"] and source_ok(rec, site)
        cue_ok = base_ok and first[0]["eligible"] and source_ok(first[0], site)
        for index, k in enumerate(p.FACTORS):

            def numerator(key, j=index):
                return changes[key][:, 0, j, 1]

            tag = site + ".movement_" + k
            v = numerator(site)
            add(tag, "raw", v)
            for ctl in controls:
                add(tag, ctl, v - numerator(ctl))
            if site != "stream":
                extra = site + ".complement_" + k
                add(extra, "raw", v)
                add(extra, "drop", numerator("all") - numerator("rest" + site[1:]))
                if (
                    len(p.SINGLES) > 1
                    and k in p.CHOICE
                    and site == "h" + str(p.CHOICE[k])
                ):
                    other = next(h for h in p.SITES[1:] if h != site)
                    add(site + ".larger_" + k, other, v - numerator(other))
        for mode in ("total", *MODES):
            for k in ("gate",) if mode == "total" else KEYS:
                tag = site + "." + (mode if mode == "total" else mode + "_" + k)
                sign = 1 if k == "gate" else -1
                for metric, measure in scores.items():
                    v = sign * effect(measure, site, mode, k)
                    add(tag, metric + "_raw", v)
                    for ctl in controls:
                        add(
                            tag,
                            metric + "_" + ctl,
                            v - sign * effect(measure, ctl, mode, k),
                        )
                    if mode != "total":
                        for ref in (
                            [k + "_mirror", "gate186"]
                            if k == "gate"
                            else [k + "_mirror"]
                        ):
                            add(
                                tag,
                                metric + "_" + ref,
                                v - sign * effect(measure, site, mode, ref),
                            )
                    if metric == "diff":
                        firstdiff = first[1]["diff"]
                        cue = v - sign * effect(firstdiff, site, mode, k)
                        add(tag + "_cue", "raw", cue)
                        for ctl in controls:
                            add(
                                tag + "_cue",
                                ctl,
                                cue
                                - sign
                                * (
                                    effect(measure, ctl, mode, k)
                                    - effect(firstdiff, ctl, mode, k)
                                ),
                            )
        criteria[site] = {
            "origin": base_ok,
            "cue": cue_ok,
            "local": {k: mirrors_ok(rec, site, k) for k in KEYS},
            "first_local": {k: mirrors_ok(first[0], site, k) for k in KEYS},
        }

    result = trio_stats.evaluate(terms, family=p.FAMILY)
    passed = {
        k: all(result[name]["pass"] for name in names)
        for k, names in requirements.items()
    }
    decisions = {}
    for site, quality in criteria.items():

        def ok(group, s=site):
            return passed[s + "." + group]

        total = quality["origin"] and ok("total")
        decision = {
            "total": total,
            "total_cue": total and quality["cue"] and ok("total_cue"),
        }
        for k in KEYS:
            actions = [mode + "_" + k for mode in MODES]
            local = quality["origin"] and quality["local"][k] and all(map(ok, actions))
            decision[k + "_local"] = local
            decision[k + "_cue"] = (
                local
                and quality["cue"]
                and quality["first_local"][k]
                and all(ok(a + "_cue") for a in actions)
            )
            if k != "both":
                decision[k + "_path"] = total and local and ok("movement_" + k)
                decision[k + "_path_cue"] = (
                    decision[k + "_path"]
                    and decision["total_cue"]
                    and decision[k + "_cue"]
                )
        for k in p.FACTORS:
            decision["movement_" + k] = quality["origin"] and ok("movement_" + k)
            if site != "stream":
                decision["complement_" + k] = rec["eligible"] and ok("complement_" + k)
                if site + ".larger_" + k in passed:
                    decision["larger_" + k] = rec["eligible"] and ok("larger_" + k)
        for mode, tests in signs[site].items():
            decision["strict_" + mode] = quality["origin"] and all(
                t["pass"] for t in tests.values()
            )
        decisions[site] = decision
    return {
        "quality": criteria,
        "contrasts": result,
        "groups": passed,
        "strict": signs,
        "decisions": decisions,
    }


def main(root=p.ROOT):
    jobs, hashes = load(root)
    rows = {}
    decisions = []
    budget = 0
    for i, panel in enumerate(p.PANELS):
        cells = {frame: cell(jobs, i, frame) for frame in p.FRAMES}
        for frame, c in cells.items():
            report = c[0].copy()
            if frame != "first":
                audit = analyze(c, cells["first"])
                budget += len(audit["contrasts"]) + len(p.SITES) * 9
                report.update(audit)
                decisions.append(audit["decisions"])
            rows[panel + "." + frame] = report
    check(len(decisions) == 4 and budget <= p.FAMILY, "family")
    verdict = {
        site: {k: all(x[site][k] for x in decisions) for k in decisions[0][site]}
        for site in p.SITES
    }
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "choice": p.CHOICE,
        "tests": budget,
        "verdict": verdict,
        "cells": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
