"""Generate a local view of dose, transmission and calibrated decision changes."""

import hashlib
import json

from experiments.cale import pivot_maple as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    a = json.loads((root / "pivot-maple.json").read_bytes())
    check(
        a["count"] == 6768 and a["spec"] == p.spec() and len(a["frames"]) == 12,
        "paired tests",
    )
    for name, h in a["hashes"].items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == h, "input hash")
    frames = {}
    for name, v in a["frames"].items():
        frame = {"original": v["original"][0][1]}
        for k in p.LEVELS:
            z = v["swap"][k]
            f = v["fixed"][k]
            margin = z["margin"]
            factors = z["factors"]
            q = {
                "effects": {n: t[1] for n, t in factors["effects"].items()},
                "sign": f["verdict"],
                "dose": {
                    q: [-t["gap"][0], t["gap"][1], t["C"][1], t["T"][1]]
                    for q, t in f["last"].items()
                },
                "restored": factors["restoration"]["restored"][1],
                "native": v["fixed"][p.NATIVE]["last"]["base"]["gap"][1],
                "messages": {
                    n: x["value"][1]
                    for n, x in z["paths"]["messages"]["effects"].items()
                },
                "split": {
                    n: x["value"][1] for n, x in z["paths"]["base"]["effects"].items()
                },
                "raw": margin["raw"]["all"],
            }
            for target in p.TARGETS:
                x = margin[str(target)]
                q[str(target)] = {
                    "valid": x["valid"],
                    "count": x["match"]["supported"]["n"],
                    "all": x["match"]["all"],
                    "plus": x["plus"]["all"]["lost"],
                    "minus": x["minus"]["all"]["lost"],
                }
            frame[k] = q
        frames[name] = frame
    template = (root / "pivot-maple.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(frames, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
