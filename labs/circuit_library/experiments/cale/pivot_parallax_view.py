"""Offline explorer built solely from the paired experiment and its verified files."""

import hashlib
import json

from experiments.cale import pivot_parallax as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-parallax.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 4448, "report")
    for path, h in report["hashes"].items():
        check(hashlib.sha256((root / path).read_bytes()).hexdigest() == h, "provenance")
    jobs = [
        json.loads((root / f"pivot-421/parallax-{j}.json").read_bytes())
        for j in range(3)
    ]
    out = {}
    for i in range(24):
        group = i // 8
        pos = 0 if i % 2 == 0 else -1
        if group < 2 and (group == 0) != (pos == -1):
            continue
        key = ".".join((p.PANELS[group], *p.FRAMES[i % 8]))
        info = {}
        for ch in "BD":
            cell = report["cells"][key + "." + ch]
            pts = []
            for n, pair in enumerate(p.pairs()[group * 96 : (group + 1) * 96]):
                j = int(pair[0][pos] != ch)
                r = n // 3 * 2 + j
                record = jobs[n % 3]["rows"][i]
                states = []
                for name in p.STATES:
                    v = record["reader"][name]
                    states.append(
                        [
                            v["other"][1][r],
                            *v["original"][r],
                            *v["erase"][r],
                            *v["invert"][r],
                        ]
                    )
                pts.append([pair[j], record["coefficient"][r], *states])
            info[ch] = {
                "points": pts,
                "stages": cell["verdict"],
                "score": {
                    k: {method: v["choice"] for method, v in modes.items()}
                    for k, modes in cell["reader"].items()
                },
            }
        out[key] = info
    template = (root / "pivot-parallax.html.in").read_text()
    check(len(out) == 16 and template.count("@@DATA@@") == 1, "view coverage")
    return template.replace(
        "@@DATA@@",
        json.dumps(out, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    print(build(), end="")
