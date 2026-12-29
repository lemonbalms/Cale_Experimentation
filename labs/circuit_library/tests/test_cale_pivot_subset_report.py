import pytest

from experiments.cale import pivot_subset_report as r

p = r.p


def test_threshold_and_conditional_dependencies():
    z = p.preflight.read(p.ROOT / "pivot-subset.json")
    assert r.main() == z
    checks = {k: {"pass": True} for k in z["cohorts"]["274"]["tests"]}
    gates = {"A": {"pass": True}, "B": {"pass": True}}
    assert all(r.verdict(gates, checks).values())
    checks["B.selected.cut.1.margin"]["pass"] = False
    v = r.verdict(gates, checks)
    assert not v["B.selective.1"] and not v["B.sufficient.1"] and not v["B.over_linear"]
    assert v["B.joint"] and v["B.selective.0"] and v["A.majority"]
    checks["A.early.with_list.1.wins"]["pass"] = False
    v = r.verdict(gates, checks)
    assert not v["A.joint"] and not v["A.add.1"] and v["A.tail"]


def test_all_joint_successes_and_strongest_controls_from_raw_first_tokens():
    z = p.preflight.read(p.ROOT / "pivot-subset.json")
    source = [
        p.preflight.read(p.ROOT / "pivot-274" / f"subset-{j}.json") for j in range(3)
    ]
    # Offsets are paired arm indices in the released study, independent of p.CELLS.
    cells = (0, 26, 27, 28, 5, 8, 9, 7)
    for a, key in enumerate(("274", "275")):
        group = z["cohorts"][key]
        for b, label in enumerate(("A", "B")):
            joint = [0, 0]
            add = cut = 0
            for i, word in enumerate(group["words"]):
                shard = source[i % 3]
                idx = 64 * a + 32 * b + i // 3
                assert shard["words"][idx] == word
                q = shard["scores"][idx]
                best = [
                    u[0] if v[0] > v[1] else None
                    for u, v in zip(q["top"], q["values"], strict=True)
                ]
                for t in (0, 1):
                    hits = [int(u == ord(word[3 - 3 * t]) - 33) for u in best[t::2]]
                    code = "".join(str(hits[j]) for j in cells)
                    assert code == group["profiles"][label][t]["rows"][i]
                    joint[t] += int(
                        code == "00000101" and best[t] == ord(word[3 * t]) - 33
                    )
                    if t:
                        add += hits[10] - max(hits[5], hits[12], hits[14])
                        cut += min(hits[7], hits[13], hits[15]) - hits[11]
            assert joint == [v["joint"] for v in group["profiles"][label]]
            for side, n in (("add", add), ("cut", cut)):
                assert group["tests"][f"{label}.selected.{side}.1.wins"][
                    "mean"
                ] == pytest.approx(n / 96, abs=1e-8)
