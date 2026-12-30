"""Independent audits from first and second predictions and raw B/D logits."""

import json

import numpy as np
import pytest
import test_cale_pivot_strand_audit as audit

from experiments.cale import pivot_beacon as beacon
from experiments.cale import pivot_iris as iris
from experiments.cale import pivot_ribbon as ribbon


def stream(cell, first, last, test):
    audit.primary(ribbon, cell, first, last, test)
    for key in ("core.side", "core.axis", "axis.core", "both.core", "core.both"):
        a, b = key.split(".")
        test(cell["comparison"][key], last[a]["T"], last[b]["T"])


def mixer(cell, first, last, test):
    native = iris.NATIVE
    for mask in range(1, 8):
        key = "core." + str(mask)
        t = last[key]["T"]
        rec = cell["tests"][str(mask)]
        test(rec["overNative"], t, last[native]["T"])
        test(rec["overFirst"], t, first[key]["T"])
        test(rec["loss"], last[native]["C"], last[key]["C"])
        for suffix in ("plus", "minus"):
            test(rec[suffix], t, last[f"core.{suffix}.{mask}"]["T"])
    for bit in (1, 2, 4):
        rec = cell["tests"]["omit" + str(bit)]
        a, b = last["core.7"], last["core." + str(7 - bit)]
        test(rec["drop"], a["T"], b["T"])
        test(rec["reverse"], b["T"], a["T"])
        test(rec["recover"], b["C"], a["C"])
        test(rec["hurt"], a["C"], b["C"])


def reader(cell, first, last, test, raw, i, j):
    panel = beacon.PANELS[i // 8]
    start = (i // 8) * 96
    pairs = beacon.pairs()[start : start + 96]
    for z, frame in enumerate((first, last)):
        for k, item in frame.items():
            values = []
            for idx, pair in enumerate(pairs):
                a = pair[0][-1] != panel[j]
                row = (idx // 3) * 2 + int(a)
                v = raw[idx % 3]["rows"][i + z]["scores"][k]["letters"][row]
                letter = panel[j] if panel == "BD" else pair[0][0]
                assert letter in "BD"
                values.append((v[1] - v[3]) * (1 if letter == "B" else -1))
            item["oriented"] = np.array(values)

    def measures(mode):
        n, c = [beacon.arm(mode, state) for state in beacon.STATES]
        lastgap = last[n]["oriented"] - last[c]["oriented"]
        firstgap = first[n]["oriented"] - first[c]["oriented"]
        return {
            "clean_first": first[n]["oriented"],
            "clean_last": last[n]["oriented"],
            "post": -last[c]["oriented"],
            "response": lastgap,
            "cue": lastgap - firstgap,
            "loss_last": last[n]["C"].astype(int),
            "loss_first": first[n]["C"].astype(int),
            "suppressed": last[c]["T"].astype(int),
            "recovered": -last[c]["C"].astype(int),
        }

    base = measures("original")
    for target in ("erase", "invert"):
        rec = cell["results"][target]
        edit = measures(target)
        for key in base:
            diff = base[key] - edit[key]
            level = (
                0
                if key in ("loss_last", "loss_first", "suppressed", "recovered")
                else 1
            )
            check = rec["tests"][key]
            test(check["threshold"], diff > level, diff < level)
            assert rec["means"][key][0] == pytest.approx(diff.mean())
            for idx, tag in enumerate(("plus", "minus"), 1):
                sham = measures(target + "_" + tag)[key]
                test(check[tag], sham > edit[key], sham < edit[key])
                assert rec["means"][key][idx] == pytest.approx(
                    (base[key] - sham).mean()
                )


@pytest.mark.parametrize(
    ("n", "name", "plan"),
    [(418, "ribbon", ribbon), (419, "iris", iris), (420, "beacon", beacon)],
)
def test_all_paired_signs_and_raw_choices(n, name, plan):
    d = json.loads((plan.ROOT / f"pivot-{name}.json").read_text())
    raw = [
        json.loads((plan.ROOT / f"pivot-{n}/{name}-{i}.json").read_text())
        for i in range(3)
    ]
    count = 0

    def test(rec, a, b):
        nonlocal count
        audit.audit_sign(rec, a, b, plan.FAMILY)
        count += 1

    for i in range(0, 24, 2):
        for j, ch in enumerate(plan.PANELS[i // 8]):
            key = ".".join((plan.PANELS[i // 8], *plan.FRAMES[i % 8][:2], ch))
            pair = [audit.replay(plan, raw, d, k, j) for k in (i, i + 1)]
            cell = d["cells"][key]
            if n == 420:
                reader(cell, *pair, test, raw, i, j)
            elif n == 419:
                mixer(cell, *pair, test)
            else:
                stream(cell, *pair, test)
    assert count == d["count"]
