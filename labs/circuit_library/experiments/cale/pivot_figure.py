"""Generate a self-contained Korean viewer with signed score sources and individual decisions."""

import hashlib
import json
from pathlib import Path

from experiments.cale import (
    pivot_dial,
    pivot_edge,
    pivot_relay,
    pivot_writer,
    preflight,
)
from experiments.cale.causal_stats import check

ROOT = Path(__file__).resolve().parent
STUDIES = (
    (
        pivot_relay,
        "relay",
        (
            "clean",
            "prefix",
            "post19",
            "post23",
            "post27",
            "send.all",
            "hold.all",
            "send.tail",
            "send.data",
            "send.linear",
            "send.full",
        ),
    ),
    (
        pivot_dial,
        "dial",
        ("clean", "swap", "mirror", "erase", "first", "last", "sites", "post27"),
    ),
    (
        pivot_edge,
        "edge",
        (
            "clean",
            "post19",
            "post27",
            "add.all",
            "block.all",
            "add.ltail",
            "block.ltail",
            "add.tail",
            "block.tail",
            "add.data",
            "block.data",
        ),
    ),
    (
        pivot_writer,
        "writer",
        (
            "clean",
            "swap",
            "mid",
            "small",
            "medium",
            "large",
            "set",
            "plus",
            "minus",
            "post19",
            "post27",
            "send_tail",
            "hold_tail",
            "send_seps",
            "hold_seps",
        ),
    ),
)


def decision(row, w, t, j):
    v, b = row["values"][j]
    best = row["top"][j][0]
    symbol = chr(best + 33) if 32 <= best < 58 else "기타"
    target = ord(w[3 * (1 - t)]) - 33
    gap = row["letters"][j][target - 32] - (b if target == best else v)
    return ["동점" if v == b else symbol, gap]


def build(root=ROOT):
    data = {}
    for study, key, options in STUDIES:
        ref = preflight.read(root / f"pivot-{key}.json")
        ordered = [None] * 192
        for j in range(3):
            rel = f"pivot-{study.GROUPS[0]}/{key}-{j}.json"
            path = root / rel
            check(
                hashlib.sha256(path.read_bytes()).hexdigest() == ref["hashes"][rel],
                "changed evidence",
            )
            obj = preflight.read(path)
            check(len(obj["scores"]) == 64 and obj["job"] == j, "shard")
            ordered[j::3] = list(zip(obj["words"], obj["scores"], strict=True))
        for i, g in enumerate(study.GROUPS):
            rows = ordered[i * 96 : i * 96 + 96]
            words = study.panels()[i]
            check([w for w, _ in rows] == words, "examples")
            for lexical in range(2 if key == "dial" else 1):
                refgroup = ref["cohorts"][g]
                if key == "dial":
                    refgroup = refgroup[pivot_dial.NAMES[lexical]]
                arms = {}
                for tag in options:
                    byside = []
                    for t in range(2):
                        k = tag
                        if key == "writer" and tag not in study.TAGS:
                            k = ("last" if t == 0 else "first") + "." + tag
                        pos = (
                            study.TAGS.index(k) * (4 if key == "dial" else 2)
                            + 2 * lexical
                            + t
                        )
                        sample = [decision(row, w, t, pos) for w, row in rows]
                        expected = refgroup["results"][k]["other"][t]
                        check(sum(v[1] > 0 for v in sample) == expected, "winner audit")
                        byside.append(sample)
                    arms[tag] = byside
                data[g + ("-o" if lexical else "")] = {
                    "words": words,
                    "arms": arms,
                    "pass": refgroup["gate"]["pass"],
                    "study": key,
                }
    return data


def render(root=ROOT):
    page = (root / "pivot_view.html.in").read_text()
    body = json.dumps(
        build(root), separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    check(page.count("__JSON__") == 1 and "<" not in body, "data")
    return page.replace("__JSON__", body)


if __name__ == "__main__":
    print(render(), end="")
