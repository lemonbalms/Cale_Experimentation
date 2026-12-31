"""Render the natural readout and both independent intervention studies offline."""

import json
from math import isclose

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_decode as decoder
from experiments.cale import pivot_concord_report as first
from experiments.cale import pivot_parity as second
from experiments.cale import pivot_parity_report as follow
from experiments.cale.causal_stats import check

SAMPLES = (0, 47, 95, 96, 143, 191)
HEADS = ("seven", "six", "joint")


def examples(capture):
    data = decoder.grid(capture)
    frames = []
    for c in range(3):
        sums = np.zeros(3, dtype=int)
        count = np.zeros(3, dtype=int)
        sample = []
        for i in range(0, 24, 2):
            block, panel, frame, _ = p.indices(i)
            if panel != c:
                continue
            x = data[i : i + 2].swapaxes(0, 1)[:, :, :, :3]
            word = p.words(i)
            ids = np.array(
                [
                    [[ord(row[z][5 * q]) - 65 for row in word] for q in range(2)]
                    for z in range(2)
                ]
            )
            hit = (x.argmax(-1) == ids[..., None]) & (
                (x == x.max(-1, keepdims=True)).sum(-1) == 1
            )
            sums += hit.sum((0, 1, 2))
            d = decoder.decompose(x)[2]
            top = ids[0, 0, :, None]
            low = ids[1, 0, :, None]
            valid = (
                (d.argmax(-1) == top)
                & (d.argmin(-1) == low)
                & ((d == d.max(-1, keepdims=True)).sum(-1) == 1)
                & ((d == d.min(-1, keepdims=True)).sum(-1) == 1)
            )
            count += valid.sum(0)
            for item in SAMPLES:
                if item // 96 != block:
                    continue
                idx = item % 96
                v = x[:, :, idx].reshape(4, 3, 26)
                sample.append(
                    {
                        "id": item + 1,
                        "word": word[idx],
                        "frame": frame,
                        "scores": np.concatenate([v, d[idx][None]]).round(7).tolist(),
                    }
                )
        frames.append(
            {"samples": sample, "single": sums.tolist(), "paired": count.tolist()}
        )
    return frames


def audit(doc, design, keys):
    check(
        doc["tails"] == design.TAILS
        and doc["spec"] == design.spec()
        and len(doc["rows"]) == 48
        and len(doc["summary"]) == 3,
        "study",
    )
    for c, group in enumerate(doc["summary"]):
        rows = [r for r in doc["rows"] if r["context"] == c]
        check(
            len(rows) == 16 and sum(r["eligible"] for r in rows) == group["eligible"],
            "eligibility",
        )
        for stage in p.READS:
            s = group[stage]
            for name, (lo, mean, hi) in s["ci"].items():
                check(
                    lo <= hi
                    and isclose(
                        mean,
                        sum(r[stage]["means"][name] for r in rows) / 16,
                        abs_tol=1e-8,
                        rel_tol=1e-8,
                    ),
                    "mean",
                )
            if design is p:
                for key in keys:
                    check(
                        s["both"][key]
                        == sum(
                            all(r[stage]["checks"][k][key] for k in first.PRIMARY)
                            for r in rows
                        ),
                        "gate",
                    )
                for e in p.STATES:
                    check(
                        s["events"][e]["native"]["wins"]
                        == sum(r[stage]["events"][e]["native"]["wins"] for r in rows),
                        "answers",
                    )
            else:
                for h in HEADS:
                    for key in keys:
                        check(
                            s[h]["gates"][key]
                            == sum(r[stage][h]["gates"][key] for r in rows),
                            "replication",
                        )
                    for e in ("cue", "order", "cut", "flip"):
                        check(
                            s[h]["repairs"][e]
                            == first.core.add_fields(
                                [r[stage][h]["repairs"][e] for r in rows]
                            ),
                            "repair",
                        )


def pack(a, b, c, cap):
    audit(a, p, first.GATES)
    audit(c, second, follow.GATES)
    check(
        a["hashes"] == b["hashes"]
        and a["spec"] == cap["spec"]
        and a["weights"]["pieces"] == cap["pieces"]
        and a["spec"]["pairs"] != c["spec"]["pairs"]
        and a["projection"] == c["projection"] == cap["projection"],
        "same origin",
    )
    items = examples(cap)
    for n, x in enumerate(items):
        for h, k in enumerate(HEADS):
            check(
                x["paired"][h]
                == round((b["summary"][n]["ci"][k + ".exact"][1] + 0.5) * 384),
                "natural read",
            )
    return {
        "examples": items,
        "weights": a["summary"],
        "natural": b["summary"],
        "intervention": c["summary"],
        "cos": a["weights"]["cos2"],
    }


def render(data):
    template = (p.ROOT / "pivot-concord.html.in").read_text()
    check(template.count("__DATA__") == 1, "single data payload")
    raw = json.dumps(
        data, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).replace("<", "\\u003c")
    return template.replace("__DATA__", raw)


def run(root=p.ROOT):
    docs = [
        json.loads((root / (k + ".json")).read_bytes())
        for k in (
            "pivot-concord",
            "pivot-concord-coding",
            "pivot-parity",
            "pivot-673/natural",
        )
    ]
    return render(pack(*docs))


if __name__ == "__main__":
    full.atomic(p.ROOT / "pivot-concord.html", run())
