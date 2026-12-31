import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_cacao_report as r


def test_ties_and_reversals_survive_native_and_precise_comparison():
    x = np.zeros((96, 5, 2))
    x[:, 0] = -1
    x[:24, 1, 0] = 1
    x[24:48, 1, 0] = -2
    got = r.compare(x)
    assert got["sign_changes"][1] == [[0, 0, 24], [0, 0, 24], [0, 0, 48]]
    assert not got["native"]["passed"] and got["fp64"]["passed"]
    assert got["native"]["tests"][1]["ties"] == 24
    x[2, 2, 0] = np.inf
    with pytest.raises(ValueError, match="two scores"):
        r.compare(x)


def test_historical_cutoff_applies_even_when_newer_sweep_would_pass():
    x = np.zeros((96, 5, 2))
    for i in range(4):
        x[i * 24 : i * 24 + 6, 0] = -1
    # 2^-24 is below .025/65536 but exceeds .025/524288.
    doc = r.compare(x)
    assert doc["native"]["tests"][0]["p"] == 2**-24
    assert not doc["native"]["passed"] and not doc["fp64"]["passed"]


@pytest.mark.skipif(
    not (r.p.ROOT / "pivot-cacao.json").exists(), reason="local measurements only"
)
def test_signs_and_all_native_precision_decisions_from_original_vectors():
    root = r.p.ROOT
    doc = json.loads((root / "pivot-cacao.json").read_bytes())
    jobs = [
        json.loads((root / f"pivot-627/precision-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    for index, cell in enumerate(doc["rows"]):
        i, z = divmod(index, 2)
        for key, left, right in [
            ("direct", "base", "direct"),
            ("only", "base", "only"),
            ("need", "restored", "direct"),
        ]:
            contrasts = cell["contrasts"][key]
            observed = []
            for n in range(96):
                row = jobs[n % 3][i]
                pos = n // 3 * 2 + z
                by_arm = []
                for arm in r.p.ARMS:
                    native = row["arms"][arm]
                    a = (row["base"] if left == "base" else native[left])[pos]
                    b = native[right][pos]
                    by_arm.append(
                        [(b[q] - b[q + 1]) - (a[q] - a[q + 1]) for q in (0, 2)]
                    )
                observed.append(by_arm)
            x = np.asarray(observed)
            for j, table in enumerate(contrasts["sign_changes"]):
                d = -x[:, 0] - (abs(x[:, j]) if j else 0)
                tally = np.zeros((3, 3), int)
                for a, b in np.sign(d).astype(int):
                    tally[a + 1, b + 1] += 1
                assert tally.tolist() == table
                for k, mode in enumerate(("native", "fp64")):
                    t = contrasts[mode]["tests"][j]
                    u = d[:, k]
                    a, b = int((u > 0).sum()), int((u < 0).sum())
                    assert (
                        t["positive"] == a
                        and t["negative"] == b
                        and t["ties"] == 96 - a - b
                    )
                    assert t["p"] == sum(comb(a + b, h) for h in range(b + 1)) / 2 ** (
                        a + b
                    )
                    assert t["passed"] == bool(
                        t["p"] < 0.025 / 524288
                        and u.mean() > 0
                        and min(np.sign(u).reshape(4, 24).sum(1)) > 0
                    )
    assert doc == r.audit()
