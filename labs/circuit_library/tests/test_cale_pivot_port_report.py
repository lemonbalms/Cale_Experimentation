import json
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_port_report as r
from experiments.cale import trio_stats


def test_seventy_two_stems_are_three_separate_bootstrap_blocks():
    data = np.column_stack((np.arange(72), np.repeat([0, 0, 9], 24)))
    n = 20481
    y = trio_stats.continuous_lower(data, 817, n, strata=3)
    raw = np.random.default_rng(817).integers(0, 24, size=(n, 3, 24), dtype=np.int32)
    x = data[raw + np.arange(3)[None, :, None] * 24].mean((1, 2))
    assert y[1] == 3 and np.array_equal(
        y, np.sort(x, axis=0)[(n - 1) // trio_stats.DENOM]
    )


def test_calibration_rows_never_affect_the_independent_result():
    _, _, jobs = r.load(r.p.ROOT)
    for i, panel in enumerate(r.p.PANELS):
        for index, frame in enumerate(r.p.FRAMES):
            ref = r.f.cell(jobs, i, frame, study=r.p, n=72)[0]
            cosine = r.reflection(jobs, i, frame)
            assert all(len(ref["endings"][k]["blocks"]) == 3 for k in panel)
            for worker in jobs:
                row = worker[i * 3 + index]
                for item in row["scores"].values():
                    item["letters"][48:] = [[1000] * 26] * 16
                row["reflection"][48:] = [[1000, 1000]] * 16
                row["dose"][48:] = [[1, 40]] * 16
            assert ref == r.f.cell(jobs, i, frame, study=r.p, n=72)[0]
            assert cosine == r.reflection(jobs, i, frame)
    corrupt = deepcopy(jobs[0][0])
    with pytest.raises(ValueError, match="source control"):
        r.verify_reflection(corrupt)


def test_predeclared_site_and_all_natural_conditions():
    saved = json.loads((r.p.ROOT / "pivot-port.json").read_text())
    assert r.main() == saved
    _, _, jobs = r.load(r.p.ROOT)
    for i, label in enumerate(r.p.PANELS):
        for fi, frame in enumerate(r.p.FRAMES):
            totals = []
            for j, rows in enumerate(jobs):
                row = rows[3 * i + fi]
                words = r.p.layout(j)[3 * i + fi]["words"]
                v = row["scores"]["pair.repair.gate"]
                for k, w in enumerate(words[:48]):
                    if w[-1] != "J":
                        continue
                    token = ord(w[0 if frame == "first" else -1]) - 33
                    lead = (
                        v["letters"][k][token - 32]
                        - v["values"][k][int(v["top"][k][0] == token)]
                    )
                    totals.append(lead)
            out = saved["groups"][label][frame]["endings"]["J"]["outcomes"][
                "pair.repair.gate"
            ]
            assert len(totals) == 72 and np.mean(totals) == out["gap"]
            assert sum(x > 0 for x in totals) == out["wins"]


def test_restore_counts_exclude_those_wrong_before_the_head_swap():
    _, _, jobs = r.load(r.p.ROOT)
    recovered = set()
    lost = new = tied = 0
    for i in range(2):
        _, metrics, wins, _ = r.f.cell(jobs, i, "paraphrase", study=r.p, n=72)
        original = wins["clean"][:, 0]
        changed = wins["pair"][:, 0]
        repair = wins["pair.repair.gate"][:, 0]
        lost += int((original & ~changed).sum())
        new += int((~original & ~changed & repair).sum())
        for x in np.where(original & ~changed & repair)[0]:
            pair = r.p.pairs()[i * 72 + x]
            recovered.add(next(w for w in pair if w.endswith("J")))
            tied += int(metrics["lead"]["pair"][x, 0] == 0)
    assert (lost, new, tied) == (15, 1, 2)
    assert recovered == {"DGMXJ", "KCWYJ", "ZEKTJ", "NYBZJ", "AXPWJ"}
