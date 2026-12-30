"""Verify stationarity from the synthetic calibration rows without solving again."""

import base64
import json

import numpy as np

from experiments.cale import pivot_cedar as p


def test_rebuild_mean_constraint_and_variance_penalty_from_bf16():
    rows = [
        json.loads((p.ROOT / f"pivot-426/cedar-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    report = json.loads((p.ROOT / "pivot-cedar.json").read_bytes())
    clean = []
    means = []
    shift = np.zeros((3, 2048))
    for i in range(24):
        k = i // 8
        frame = []
        for j in range(3):
            raw = rows[j][i]
            data = base64.b64decode(raw["clean"])
            expanded = np.zeros((64, 2048, 2), dtype="<u2")
            expanded[:, :, 1] = np.frombuffer(data, "<u2").reshape(64, 2048)
            x = expanded.view("<f4").reshape(64, 2048).astype(float)
            for n in range(32):
                a, b = p.pairs()[96 * k + 3 * n + j]
                frame.append(
                    x[2 * n : 2 * n + 2]
                    if a[-1] == p.PANELS[k][0]
                    else x[2 * n : 2 * n + 2][::-1]
                )
            if i % 2:
                for state in ("held", "live"):
                    shift[k] -= np.asarray(raw["sums"][state]) / 1536
        group = np.array(frame)
        clean.append(group)
        a, b = group.mean(0)
        means.extend((a, b))
        if i % 2:
            shift[k] += (a - b) / 8
    x = np.vstack(clean).reshape(-1, 2048)
    q, _ = np.linalg.qr(np.array(means).T)
    target = shift - (shift @ q) @ q.T
    for m, penalty in p.METHODS.items():
        v = np.array(report["directions"][m]["axes"])
        ctrl = np.array(report["directions"][m]["controls"])
        for w in (v, ctrl):
            assert abs(w @ q).max() < 1e-7
            assert np.max(abs(np.linalg.norm(w, axis=1) - 1)) < 1e-7
        assert abs(ctrl @ v.T).max() < 1e-7
        y = v if penalty is None else ((v @ x.T) @ x / len(x) + penalty * v)
        y -= (y @ q) @ q.T
        np.testing.assert_allclose(
            y / np.linalg.norm(y, axis=1, keepdims=True),
            target / np.linalg.norm(target, axis=1, keepdims=True),
            rtol=0,
            atol=3e-6,
        )
