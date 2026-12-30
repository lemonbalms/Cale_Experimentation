"""Compute the three fixed residual vectors from synthetic calibration sums."""

import hashlib
import json
import math

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_filament as p
from experiments.cale.causal_stats import check


def fit(root=p.ROOT):
    jobs = []
    hashes = {}
    for j in range(3):
        name = f"pivot-414/strand-{j}.json"
        raw = (root / name).read_bytes()
        job = json.loads(raw)
        check(
            job["job"] == j and job["spec"] == p.prev.spec() and len(job["rows"]) == 24,
            "414 source",
        )
        hashes[name] = hashlib.sha256(raw).hexdigest()
        jobs.append(job["rows"])
    vectors = {}
    for i, key in enumerate(p.PANELS):
        pos = i * 8 + p.FRAMES.index(("copy", "Reply", "last"))
        sums = [job[pos]["calibration"] for job in jobs]
        check(
            all(len(s) == 8192 and all(math.isfinite(x) for x in s) for s in sums),
            "source vector",
        )
        vectors[key] = [math.fsum(xs) / 96 for xs in zip(*sums, strict=True)]
        check(math.hypot(*vectors[key]) > 0, "nonzero average")
    return {
        "source": p.prev.spec(),
        "hashes": hashes,
        "vectors": vectors,
        "digest": lab_plan.digest(vectors),
    }


def read(root):
    d = preflight.read(root / "pivot-filament-calibration.json")
    check(
        d["source"] == p.prev.spec() and d["digest"] == lab_plan.digest(d["vectors"]),
        "axis provenance",
    )
    return d


if __name__ == "__main__":
    print(json.dumps(fit(), separators=(",", ":"), allow_nan=False))
