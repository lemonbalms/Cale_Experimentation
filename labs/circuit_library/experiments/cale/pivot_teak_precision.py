"""Audit standalone arithmetic without moving weights or hidden states."""

import hashlib
import json
import math
import re

from experiments.cale import pivot_teak as p
from experiments.cale.causal_stats import check

PLAN = "2a627f4dfcc9f80649d7644be8c55cfb4b4e935917051272728bf91fa230d44e"
FRAMES = (8, 9, 16, 17, 24, 25, 32, 33)
KEYS = ("act", "up", "mid", "output")
GRIDS = ("narrow", "rows", "columns", "front", "original")


def validate(doc):
    check(
        doc["plan"] == PLAN and set(doc["frames"]) == set(map(str, FRAMES)),
        "branch protocol",
    )
    for k in ("weights", "features", "reference", "result", "source", "tokens"):
        check(re.fullmatch("[a-f0-9]{64}", doc[k]), "fingerprint")
    for key in KEYS:
        overall = doc["all"][key]
        frames = [doc["frames"][str(i)][key] for i in FRAMES]
        for item, n in [(overall, 512), *((f, 64) for f in frames)]:
            check(
                item["rows"] == n
                and 0 <= item["exact"] <= n
                and all(
                    math.isfinite(item[k]) and item[k] >= 0
                    for k in ("relative", "worst", "maxAbs")
                )
                and item["relative"] <= item["worst"] + 1e-10
                and (item["exact"] == n)
                == (item["maxAbs"] == 0)
                == (item["worst"] == 0),
                "exactness",
            )
        check(
            sum(f["exact"] for f in frames) == overall["exact"]
            and all(
                overall[k] == max(f[k] for f in frames) for k in ("worst", "maxAbs")
            ),
            "frame summary",
        )


def combine(rows):
    return {
        "rows": sum(v["rows"] for v in rows),
        "exact": sum(v["exact"] for v in rows),
        "maxGroupRelative": max(v["relative"] for v in rows),
        "worst": max(v["worst"] for v in rows),
        "maxAbs": max(v["maxAbs"] for v in rows),
    }


def verify_grid(doc, base):
    check(set(doc) == set(GRIDS), "diagnostic conditions")
    for mode, item in doc.items():
        check(
            item["device"] == "grid-" + mode
            and all(
                item[k] == base[k]
                for k in (
                    "source",
                    "tokens",
                    "weights",
                    "reference",
                    "features",
                    "ids",
                    "job",
                    "plan",
                )
            ),
            "diagnostic source",
        )
        validate(item)
    check({**doc["narrow"], "device": "cuda"} == base, "unmodified CUDA replay")


def main(root=p.ROOT):
    src = json.loads((root / "pivot-teak.json").read_bytes())
    ids = sorted(src["selected"]["eight"])
    data = {}
    hashes = {}
    for j in range(3):
        for device in ("cpu", "cuda"):
            name = f"pivot-489/precision/{j}-{device}.json"
            raw = (root / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            doc = json.loads(raw)
            validate(doc)
            check(
                doc["ids"] == ids
                and doc["device"] == device
                and doc["job"] == j
                and doc["source"] == src["hashes"][f"pivot-489/teak-{j}.json"],
                "worker origin",
            )
            data[j, device] = doc
        check(
            all(
                data[j, "cpu"][k] == data[j, "cuda"][k]
                for k in ("reference", "features", "tokens")
            ),
            "same inputs",
        )
    check(
        len({v["weights"] for v in data.values()}) == 1
        and all(
            len({v[k] for v in data.values()}) == 3 for k in ("features", "tokens")
        ),
        "candidate identity",
    )
    result = {
        "plan": PLAN,
        "hashes": hashes,
        "ids": ids,
        "weights": data[0, "cpu"]["weights"],
    }
    devices = ["cpu", "cuda"]
    if (root / "pivot-489/grids").exists():
        for j in range(3):
            name = f"pivot-489/grids/{j}-grid.json"
            raw = (root / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            doc = json.loads(raw)
            verify_grid(doc, data[j, "cuda"])
            for mode in GRIDS:
                data[j, mode] = doc[mode]
        devices.extend(GRIDS)
    for device in devices:
        jobs = [data[j, device] for j in range(3)]
        result[device] = {
            "overall": {k: combine([x["all"][k] for x in jobs]) for k in KEYS},
            "frames": {
                str(i): {
                    k: combine([x["frames"][str(i)][k] for x in jobs]) for k in KEYS
                }
                for i in FRAMES
            },
        }
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
