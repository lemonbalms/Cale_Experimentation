"""Paired, list-level tests for the frozen 212 and 213 location and path hypotheses."""

import json

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import spacing_data as data
from experiments.cale import spacing_plan as p
from experiments.cale.causal_stats import check


def lists(v):
    check(v.shape[0] == 96 and np.isfinite(v).all(), "strata")
    return v.reshape(96, -1).mean(1)


def hypotheses(scores, y, forms=p.FORMS):
    # [list, spelling, label family, slot, front-label order, output letter]
    check(
        set(scores) == {"base", *p.ARMS}
        and y.shape == (96, len(forms), 2, 2, 2)
        and forms in (p.FORMS, (-1, 0, 1, 2, 4)),
        "coverage",
    )
    goal = y[..., ::-1]
    check(np.all(y != goal), "no label change")
    target = {k: data.strength(z, goal) for k, z in scores.items()}
    original = {
        k: data.strength(z, y)
        for k, z in scores.items()
        if k in {"base", "l", "b.block", "s.block"}
    }

    def gap(a):
        return (
            np.take_along_axis(a, goal[..., None], axis=-1)[..., 0]
            - np.take_along_axis(a, y[..., None], axis=-1)[..., 0]
        )

    terms = {}

    def term(group, comparison, x):
        name = f"{group}/{comparison}"
        check(name not in terms, "duplicate test")
        terms[name] = lists(x)

    for width, spelling in (("94", slice(0, 1)), ("95", slice(1, None))):

        def primary(t, form=spelling):
            return t[:, form, :, 0, 0]

        for cut, other in (("b", "s"), ("s", "b")):
            site = width + "." + cut + "_site"
            path = width + "." + cut + "_path"
            pair = "l" + cut
            mixed = (
                gap(scores[pair])
                - gap(scores[cut])
                - gap(scores["l"])
                + gap(scores["base"])
            )
            term(site, "interaction", primary(mixed))
            for metric in ("margin", "choice"):
                q = {k: primary(r[metric]) for k, r in target.items()}
                term(site, metric + ".changed", q[pair])
                for control in (
                    "l",
                    cut,
                    "lc",
                    "ld",
                    cut + ".n0",
                    cut + ".n1",
                    "l" + other,
                ):
                    term(site, metric + "." + control, q[pair] - q[control])
                keep = cut + ".keep"
                block = cut + ".block"
                for k in ("lj", keep):
                    term(path, metric + ".new_" + k, q[k])
                for k in ("l", block):
                    term(path, metric + ".old_" + k, primary(original[k][metric]))

                def distance(k, a, m=metric, v=q):
                    if m == "margin":
                        return np.abs(v[k] - v[a])
                    return primary((target[k]["win"] != target[a]["win"]).astype(float))

                for control in ("l", block, other + ".keep", keep + "0", keep + "1"):
                    term(
                        path,
                        metric + ".keep_" + control,
                        distance(control, "lj") - distance(keep, "lj"),
                    )
                for control in (
                    "lj",
                    keep,
                    other + ".block",
                    cut + ".near",
                    block + "0",
                    block + "1",
                ):
                    term(
                        path,
                        metric + ".block_" + control,
                        distance(control, "l") - distance(block, "l"),
                    )
        for metric in ("margin", "choice"):
            q = {k: target[k][metric][:, spelling] for k in ("l", "lj", "lr")}
            for slot in (0, 1):
                v = q["l"][:, :, :, slot]
                term(f"{width}.order{slot + 1}", metric, v[..., 1] - v[..., 0])
            diff = q["lj"] - q["lr"]
            d = diff[:, :, :, 0] - diff[:, :, :, 1]
            term(width + ".slot", metric, d)
            for j in (0, 1):
                term(f"{width}.slot_order{j}", metric, d[..., j])
            term(width + ".first_J", metric, diff[:, :, :, 0])
            term(width + ".second_R", metric, -diff[:, :, :, 1])
    for metric in ("margin", "choice"):
        e = target["lb"][metric] - target["ls"][metric]
        intact = original["base"][metric]
        for slot in (0, 1):
            i = 2 + slot  # 2 is mask 1 and 3 is mask 2.
            for control in (1, 5 - i, forms.index(4)):
                diff = e[:, i, :, slot, :] - e[:, control, :, slot, :]
                for name, sign in (("up", 1), ("down", -1)):
                    term(
                        f"fusion{slot + 1}_{name}",
                        metric + "." + str(forms[control]),
                        diff * sign,
                    )
            for control in (1, forms.index(4)):
                term(
                    f"intact_drop{slot + 1}",
                    metric + "." + str(forms[control]),
                    intact[:, control, :, slot, :] - intact[:, 3, :, slot, :],
                )
    return terms, target


def decide(contrasts):
    groups = {}
    for name, value in contrasts.items():
        group, key = name.split("/")
        v = groups.setdefault(group, {"tested": 0, "failed": []})
        v["tested"] += 1
        if not value["pass"]:
            v["failed"].append(key)
    check(len(groups) == 28, "missing test group")
    for group, v in groups.items():
        v["pass"] = not v["failed"]
        if group.endswith("_path"):
            v["site"] = not groups[group.replace("_path", "_site")]["failed"]
            v["pass"] &= v["site"]
    return groups


def describe(target, y, forms=p.FORMS):
    # Keep ties, unqueried choices and mistakes. Every cell includes both label families.
    panels = {}
    slices = [(str(k), slice(j, j + 1)) for j, k in enumerate(forms)] + [
        ("95", slice(1, None))
    ]
    for form, section in slices:
        for slot, order in ((0, 0), (0, 1), (1, 0), (1, 1)):
            idx = np.s_[:, section, :, slot, order]
            goal = y[..., ::-1][idx]
            base = y[idx]
            wins = {k: r["win"][idx] for k, r in target.items()}
            counts = {}
            for k, w in wins.items():
                counts[k] = {
                    "peer": int((w == goal).sum()),
                    "old": int((w == base).sum()),
                    "ties": int((w == 4).sum()),
                    "other": int(((w != 4) & (w != base) & (w != goal)).sum()),
                    "margin": round(float(target[k]["margin"][idx].mean()), 8),
                }
            chain = {}
            switched = (wins["l"] == base) & (wins["lj"] == goal)
            for cut in p.CUTS:
                block = wins[cut + ".block"] == base
                keep = wins[cut + ".keep"] == goal
                ok = switched & block & keep
                other = "b" if cut == "s" else "s"
                stable = (
                    (wins["base"] == base)
                    & (wins["full"] == goal)
                    & (wins["l" + cut] == goal)
                )
                for arm in (
                    cut,
                    "lc",
                    "ld",
                    "l" + other,
                    cut + ".n0",
                    cut + ".n1",
                    other + ".keep",
                    cut + ".keep0",
                    cut + ".keep1",
                ):
                    stable &= wins[arm] == base
                for arm in (
                    other + ".block",
                    cut + ".near",
                    cut + ".block0",
                    cut + ".block1",
                ):
                    stable &= wins[arm] == goal
                chain[cut] = {
                    "switch": int(switched.sum()),
                    "block": int((switched & block).sum()),
                    "keep": int((switched & keep).sum()),
                    "both": int(ok.sum()),
                    "controls_too": int((ok & stable).sum()),
                }
            panels[f"{form}.{slot + 1}.{order}"] = {
                "n": base.size,
                "scores": counts,
                "chains": chain,
            }
    return panels


def study(root, g, spec=p, reader=data):
    halves = [reader.half(root, seed) for seed in spec.COHORTS[g]]
    y = reader.labels(halves[0][0] + halves[1][0])
    z = np.concatenate([a[1] for a in halves], axis=1).reshape(
        len(p.KEYS), *reader.SHAPE, 4
    )
    by = dict(zip(p.KEYS, z, strict=True))
    result = {"files": [v for half in halves for v in half[2]]}
    for view, suffix in (("live", ""), ("fixed", ".fixed")):
        scores = {"base": by["base"]} | {k: by[k + suffix] for k in p.ARMS}
        terms, target = hypotheses(scores, y, spec.FORMS)
        contrasts = data.tests(terms)
        result[view] = {
            "verdict": decide(contrasts),
            "contrasts": contrasts,
            "panels": describe(target, y, spec.FORMS),
        }
    return result


def report(root=p.ROOT, *, spec=p, reader=data, expected=9168):
    references = reader.gate(root)
    check(spec.unique() == expected, "previous inputs")
    studies = {g: study(root, g, spec, reader) for g in spec.COHORTS}
    views = [s[name] for s in studies.values() for name in ("live", "fixed")]
    n = sum(len(v["contrasts"]) for v in views) + sum(
        len(ref["tests"]) + len(ref.get("diagnostic", {}).get("tests", {}))
        for ref in references.values()
    )
    check(n <= data.BUDGET, "multiplicity")
    return {
        "plan": lab_plan.digest(spec.RULES),
        "native": lab_plan.digest(references),
        "tests": n,
        "replicated": {
            group: all(view["verdict"][group]["pass"] for view in views)
            for group in views[0]["verdict"]
        },
        "studies": studies,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
