"""Paired evaluation and release decisions. Pure CPU checks also work without a model."""

from experiments.cale import wsp_harness as harness
from experiments.cale import wsp_plan as plan


def measurements(rows, base, seconds):
    if not rows or len({x["item"] for x in rows}) != len(rows):
        raise ValueError("need unique records")
    return {
        "scores": plan.totals(rows),
        "groups": {
            g: plan.totals([r for r in rows if r["group"] == g])
            for g in plan.DOMAINS
            if any(r["group"] == g for r in rows)
        },
        "seconds": None if seconds is None else round(seconds, 4),
        "passed": plan.passed(base, rows),
        "losses": [
            c["item"]
            for b, c in zip(base, rows, strict=True)
            if b["content"] and not c["content"]
        ],
        "lengths": harness.paired_lengths(base, rows),
    }


def targets(sc, seconds):
    limits = plan.RULES["targets"]
    totals = plan.totals(sc)
    return {
        "strict": totals["strict"] >= limits["strict"],
        "content": totals["content"] >= limits["content"],
        "tokens": totals["n_tokens"] <= limits["tokens"],
        "seconds": seconds is not None and seconds <= limits["seconds"],
    }


def decisions(sel, guard, reg, timing):
    """The guard can veto the dev choice, never redirect selection to a runner-up."""
    winner, blend, edit = sel["policy"], sel["blend"], sel["best_edit"]

    def clean(key):
        return plan.passed(guard["base"], guard[key]) and plan.passed(
            reg["base"], reg[key]
        )

    def beats(key, ref):
        return all(plan.rank(p[key]) < plan.rank(p[ref]) for p in (guard, reg))

    result = {
        "policy": winner,
        "policy_no_regression": clean(winner),
        "edit_beats_base_and_random": clean(edit)
        and beats(edit, "base")
        and beats(edit, "random"),
        "edit_plus_brief_beats_brief": clean("combined") and beats("combined", "brief"),
        "targets": {
            k: targets(reg[k], timing[k]) for k in reg if timing[k] is not None
        },
        "specialists": {},
    }
    for group, key in sel["specialists"].items():
        scope = [x for x in guard[key] if x["group"] == group]
        result["specialists"][group] = (
            bool(scope)
            and all(
                plan.passed(guard[ref], guard[key], group) for ref in ("base", winner)
            )
            and sum(x["content"] for x in scope) >= 0.75 * len(scope)
        )
    result["composition"] = bool(
        blend
        and sel["eligible"]
        and clean(blend)
        and len(result["specialists"]) == len(plan.DOMAINS)
        and all(result["specialists"].values())
        and plan.passed(guard[winner], guard[blend])
        and plan.passed(reg[winner], reg[blend])
    )
    result["blend_beats_shuffle"] = bool(
        blend and plan.rank(guard[blend]) < plan.rank(guard["shuffle"])
    )
    eligible = clean(winner) and all(result["targets"][winner].values())
    if winner == edit:
        eligible &= result["edit_beats_base_and_random"]
    if winner == "combined":
        eligible &= result["edit_plus_brief_beats_brief"]
    result["promoted_policy"] = winner if eligible else None
    result["promoted_blend"] = (
        blend
        if eligible
        and result["composition"]
        and result["blend_beats_shuffle"]
        and all(result["targets"][blend].values())
        else None
    )
    return result


def check_rows(series):
    for name, rows in series.items():
        for row in rows:
            if (
                set(row) != {"item", "group", "content", "strict", "cut", "n_tokens"}
                or type(row["n_tokens"]) != int
                or not 0 <= row["n_tokens"] <= 512
                or row["group"] not in plan.DOMAINS
                or any(type(row[k]) != bool for k in ("strict", "content", "cut"))
            ):
                raise ValueError(f"invalid row in {name}")
            if row["cut"] and (row["content"] or row["strict"]):
                raise ValueError("credit for timeout")
        if [r["group"] for r in rows] != [r["group"] for r in series["base"]]:
            raise ValueError("unpaired groups")


def summarize(bundle):
    result = {}
    for key, n in (("guard", 18), ("regression", 40)):
        data = bundle[key]
        check_rows(data)
        if len(data["base"]) != n:
            raise ValueError("panel size changed")
        result[key] = {
            name: measurements(sc, data["base"], bundle["times"][key][name])
            for name, sc in data.items()
        }
    result["decision"] = decisions(
        bundle["selection"],
        bundle["guard"],
        bundle["regression"],
        bundle["times"]["regression"],
    )
    return result
