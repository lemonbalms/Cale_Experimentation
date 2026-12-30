"""Independent check of protected least squares, norm controls and tie handling."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_birch_report as r


def test_dependent_inputs_are_protected_and_null_vector_is_rejected():
    x = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], float)
    delta = np.array([[-1, -1, -1, 0], [1, 1, 1, 0]], float)
    z = np.array([[-1, 2], [1, -2]])
    sign = np.array([-1, 1])
    a = r.fit(x, delta, z, sign)
    assert a["rank"] == 1
    assert a["diagnostics"]["shield"]["native"] == [0, 0]
    assert np.allclose(a["diagnostics"]["shield"]["error"], 0)
    assert not np.allclose(a["diagnostics"]["plain"]["native"], 0)
    with pytest.raises(ValueError, match="missing direction"):
        r.fit(x, x, z, sign)


def test_solve_again_from_normal_equations_and_all_raw_rows():
    p = r.p
    report = json.loads((p.ROOT / "pivot-birch.json").read_bytes())
    rows = []
    for j in range(3):
        src = json.loads((p.ROOT / f"pivot-440/birch-{j}.json").read_bytes())["rows"]
        for i in (9, 11, 13, 15):
            for n in range(64):
                cue = p.pairs()[96 + 3 * (n // 2) + j][n % 2][-1]
                v = src[i]
                rows.append(
                    (
                        1 if cue == "C" else -1,
                        v["native"]["x"][n],
                        v["changed"]["x"][n],
                        v["native"]["channel"][n][:2],
                        v["changed"]["channel"][n][:2],
                    )
                )
    sign, x, y, l, h = map(np.array, zip(*rows, strict=True))
    dx, dz = y - x, h - l
    a = sign @ dx
    assert len(x) == report["rank"] == 768
    b = a - x.T @ np.linalg.solve(x @ x.T, x @ a)
    for name, q in (("plain", a), ("shield", b)):
        e = np.array(report["edits"][name])
        target = np.linalg.lstsq((dx @ q)[:, None], -dz, rcond=None)[0]
        assert np.allclose(e, np.outer(target, q), rtol=0, atol=5.01e-9)
        if name == "shield":
            assert abs(x @ e.T).max() < 1e-4
        assert np.allclose(
            r.rms(dz + dx @ e.T), report["diagnostics"][name]["error"], atol=1e-8
        )
    control = np.array(report["edits"]["plus"])
    assert np.array_equal(control, -np.array(report["edits"]["minus"]))
    assert (
        np.max(abs(control @ b / np.linalg.norm(b))) < 1e-6
        and np.max(abs(x @ control.T)) < 1e-4
    )
    assert np.allclose(
        np.linalg.norm(e, axis=1), np.linalg.norm(control, axis=1), rtol=1e-5
    )
