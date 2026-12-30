"""Build a standalone comparison of fresh token and projection interventions."""

import hashlib
import json

from experiments.cale import pivot_lexeme as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    phrase = preflight.read(root / "pivot-phrase.json")
    lexeme = preflight.read(root / "pivot-lexeme.json")
    check(
        phrase["spec"] == p.prev.spec()
        and lexeme["spec"] == p.spec()
        and lexeme["hashes"]["pivot-phrase.json"] == p.PRIOR
        and lexeme["site"] == [p.TOKEN, p.BLOCK],
        "manifests",
    )
    for report, n, key, previous in (
        (phrase, 399, "phrase", "valve"),
        (lexeme, 400, "lexeme", "phrase"),
    ):
        paths = [f"pivot-{previous}.json"] + [
            f"pivot-{i}/{k}-{j}.json"
            for i, k in ((n, key), (n - 1, previous))
            for j in range(3)
        ]
        for file in paths:
            check(
                hashlib.sha256((root / file).read_bytes()).hexdigest()
                == report["hashes"][file],
                "sealed input",
            )
    data = {"site": lexeme["site"], "panels": {}}
    for panel in p.PANELS:
        items = {}
        for name, cell in phrase["panels"][panel]["cells"].items():
            fixed = name.split(".")[int(p.TOKEN == "verb")]
            contrast = lexeme["panels"][panel][fixed]
            words = contrast["cells"][name]
            row = {"pass": cell["matched_path"], "verdict": contrast["verdict"]}
            for cue in ("first", "last"):
                before = cell[cue]
                after = words[cue]
                row[cue] = {
                    "d": before["axes"]["d"],
                    "t": before["axes"]["t"],
                    "contrast": before["axes"]["contrast"],
                    "gain": before["gain"],
                    "means": after["means"],
                    "wins": {
                        k: after["scores"][k + ".clean"]["J"]["wins"] for k in p.EDITS
                    },
                    "axis": after["dose"]["pass"],
                }
            items[name] = row
        check(len(items) == 4, "factorial")
        data["panels"][panel] = items
    page = (root / "pivot-lexeme.html.in").read_text(encoding="utf-8")
    check(page.count("@@RESULTS@@") == 1, "data slot")
    return page.replace(
        "@@RESULTS@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
