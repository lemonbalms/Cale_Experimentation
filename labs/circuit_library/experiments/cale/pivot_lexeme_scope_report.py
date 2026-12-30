"""Measure how the selected gain change depends on list ending and cue."""

import json

from experiments.cale import pivot_lexeme_report as primary
from experiments.cale import pivot_lexeme_scope as scope
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

p = primary.p
CUES = ("first", "last")
ENDS = ("J", "partner")
DIRECTIONS = ("forward", "back")
EDITS = ("native", "axis", "plus", "minus")
MEASURES = ("gain", "lead", "loss")
REFERENCES = ("native", "plus", "minus")


def response(scores, idx):
    sign = 1 if idx == 0 else -1
    out = {}
    for k in EDITS:
        clean, swap = (scores[k + "." + head] for head in p.HEADS)
        out[k] = {
            "lead": clean["lead"][:, idx],
            "loss": sign * (clean["diff"][:, idx] - swap["diff"][:, idx]),
        }
    return out


def frame(jobs, panel, f):
    rows = [job[8 * panel + p.FRAMES.index(f)] for job in jobs]
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    summary, _, scores, _ = primary.cell(jobs, panel, f)
    data = {}
    doses = {}
    for idx, key in enumerate(ENDS):
        flipped = [(y, x) for x, y in words] if idx else words
        result = response(scores, idx)
        for k in EDITS:
            y = primary.prev.select([row["gains"][k] for row in rows], flipped)
            result[k]["gain"] = primary.prev.gap(y)
        data[key] = result
        doses[key] = primary.dose(
            primary.prev.select([row["geometry"] for row in rows], flipped)
        )
    return summary["eligible"], doses, data


def terms(frames):
    out = {}
    for cue in CUES:
        for ending in ENDS:
            value = {word: frames[cue, word][ending] for word in ("Reply", "Answer")}
            out[f"natural.{cue}.{ending}"] = (
                value["Answer"]["native"]["gain"] - value["Reply"]["native"]["gain"]
            )
            for d, sign, word in zip(
                DIRECTIONS, (1, -1), ("Reply", "Answer"), strict=True
            ):
                z = value[word]
                for field in MEASURES:
                    for ref in REFERENCES:
                        out[f"{field}.{cue}.{ending}.{d}.{ref}"] = sign * (
                            z["axis"][field] - z[ref][field]
                        )
    for d in ("natural", *DIRECTIONS):

        def get(cue, ending, side=d):
            return out[
                f"natural.{cue}.{ending}"
                if side == "natural"
                else f"gain.{cue}.{ending}.{side}.native"
            ]

        for tag, sign in primary.prev.SIGNS:
            for cue in CUES:
                out[f"byEnding.{cue}.{d}.{tag}"] = 0.03 + sign * (
                    get(cue, "J") - get(cue, "partner")
                )
            for ending in ENDS:
                out[f"byCue.{ending}.{d}.{tag}"] = 0.03 + sign * (
                    get("last", ending) - get("first", ending)
                )
    for k in ("lead", "loss"):
        for d in DIRECTIONS:
            for ending in ENDS:
                for ref in REFERENCES:
                    suffix = f".{ending}.{d}.{ref}"
                    out[k + "Cue" + suffix] = (
                        out[k + ".last" + suffix] - out[k + ".first" + suffix]
                    )
    check(len(out) == 124, "scope terms")
    return out


def main(root=p.ROOT):
    jobs, hashes = primary.load(root)
    check(
        scope.DIGEST
        == "8ecd957a549a44f22ba37c0b62d96b0b33918d7ecccc05e2bb39e7a7223b11df"
        and p.TOKEN == "reply",
        "frozen secondary contrasts",
    )
    cases = {}
    for i, panel in enumerate(p.PANELS):
        todo = {}
        for verb in ("copy", "report"):
            cells = {
                (cue, reply): frame(jobs, i, (verb, reply, cue))
                for reply in ("Reply", "Answer")
                for cue in CUES
            }
            key = panel + "." + verb
            eligible = all(v[0] for v in cells.values())
            doses = {".".join(k): v[1] for k, v in cells.items()}
            cases[key] = {
                "eligible": eligible,
                "dose": all(r["pass"] for v in doses.values() for r in v.values()),
                "geometry": doses,
            }
            todo.update(
                {
                    key + "." + k + ".margin": (v, 0)
                    for k, v in terms({j: y[2] for j, y in cells.items()}).items()
                }
            )
        tests = trio_stats.evaluate(todo, family=p.FAMILY)
        for key, entry in cases.items():
            if not key.startswith(panel + "."):
                continue
            entry["tests"] = {
                k.removeprefix(key + ".").removesuffix(".margin"): v
                for k, v in tests.items()
                if k.startswith(key + ".")
            }
            counts = {}
            for name, n in (
                ("natural", 4),
                ("gain", 24),
                ("lead", 24),
                ("loss", 24),
                ("byEnding", 12),
                ("byCue", 12),
                ("leadCue", 12),
                ("lossCue", 12),
            ):
                choices = [
                    v["pass"]
                    for k, v in entry["tests"].items()
                    if k.startswith(name + ".")
                ]
                check(len(choices) == n, "complete cross")
                counts[name] = sum(choices)
            entry["counts"] = counts
            entry["gain_path"] = (
                entry["eligible"]
                and entry["dose"]
                and counts["natural"] == 4
                and counts["gain"] == 24
            )
            entry["equivalent"] = (
                entry["eligible"]
                and entry["dose"]
                and counts["byEnding"] == counts["byCue"] == 12
            )
    count = sum(len(row["tests"]) for row in cases.values())
    check(count == 496 and count + 904 <= p.FAMILY, "family")
    return {"digest": scope.DIGEST, "hashes": hashes, "count": count, "cases": cases}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
