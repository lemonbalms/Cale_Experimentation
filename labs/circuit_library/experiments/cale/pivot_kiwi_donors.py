"""Sensitivity check for the linked donor cycle. Do not pool the two passes.

Split worker-local positions 0..31 by parity before inspecting the results.
Each of the two passes contains 48 disjoint donor-recipient pairs. Reuse the
original eligibility checks, then require both passes to agree, four 12-stem
blocks per pass, both signs and three references. Check only the matching
contrast (C-A for 129, D-B for 116) for each endpoint, stage, cue and panel.
The additional 4608 one-sided checks stay within the same family budget.
"""

import hashlib
import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_kiwi as p
from experiments.cale import pivot_kiwi_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_alder_factor import tail


def split():
    j = np.arange(96)
    for parity in (0, 1):
        recipients = j[(j // 3) % 2 == parity]
        donors = (recipients + 3) % 96
        check(len(set(recipients) | set(donors)) == 96, "disjoint donors")
        yield recipients


def assess(x, plus, minus, eligible):
    check(x.shape == plus.shape == minus.shape == (96,), "96 stems")
    check(np.isfinite([x, plus, minus]).all(), "finite responses")
    report = {}
    for sign, value in (("pos", x), ("neg", -x)):
        tests = []
        for ids in split():
            for ref in (0, abs(plus), abs(minus)):
                votes = np.sign(value - ref)[ids].astype(int)
                yes, no = int((votes > 0).sum()), int((votes < 0).sum())
                blocks = votes.reshape(4, 12).sum(1).tolist()
                tests.append(
                    {"yes": yes, "no": no, "p": tail(yes, no), "blocks": blocks}
                )
        passed = eligible and all(
            z["p"] < 0.025 / p.FAMILY and min(z["blocks"]) > 0 for z in tests
        )
        report[sign] = {"pass": bool(passed), "tests": tests}
    return report


def main(root=p.ROOT):
    r = json.loads((root / "pivot-kiwi.json").read_bytes())
    check(r["spec"] == p.spec(), "manifest")
    jobs = []
    for j in range(3):
        path = f"pivot-509/kiwi-{j}.json"
        buf = (root / path).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == r["hashes"][path], "raw checksum")
        jobs.append(json.loads(buf)["rows"])
    out = defaultdict(list)
    n = 0
    for i in range(32):
        panel = p.PANELS[i // 8]
        frame = p.FRAMES[i % 8]
        for g, (_, _, metric) in p.CHANNELS.items():
            idx = int(metric == "db")

            def gap(name, i=i, g=g, idx=idx):
                z = data.read(jobs, i, "routes", g, "scores", name)
                return z[:, :, idx + 2] - z[:, :, idx]

            def response(arm, stage, gap=gap):
                end, start = (
                    ("live", "frozen") if stage == "update" else (stage, "source")
                )
                return gap(arm + "_" + end) - gap(arm + "_" + start)

            for stage in p.STAGES:
                k = "foreign_vs_local_" + stage
                values = [
                    response("foreign" + suffix, stage)
                    - response("local" + suffix, stage)
                    for suffix in ("", "_plus", "_minus")
                ]
                for j, c in enumerate(panel[:2]):
                    item = r["frames"][".".join((panel, *frame, g, c))]["comparisons"][
                        k
                    ][metric]
                    check(
                        abs(item["mean"] - values[0][:, j].mean()) < 1e-10,
                        "direct contrast",
                    )
                    verdict = assess(*(z[:, j] for z in values), item["valid"])
                    out[".".join((c, frame[-1], g, stage))].append(verdict)
                    n += sum(len(x["tests"]) for x in verdict.values())
    check(
        all(len(v) == 8 for v in out.values())
        and n == 4608
        and n + r["count"] <= p.FAMILY,
        "extra tails",
    )
    return {
        "count": n,
        "repeated": {
            k: [s for s in ("pos", "neg") if all(v[s]["pass"] for v in rows)]
            for k, rows in out.items()
        },
        "groups": out,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
