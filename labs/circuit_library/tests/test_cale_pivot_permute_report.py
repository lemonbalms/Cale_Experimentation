import json

import numpy as np
import pytest

from experiments.cale import pivot_permute_report as r

p = r.p


def test_missing_reassignment_precludes_binding_in_one_direction():
    gates = {k: [{"clean": {"pass": True}}] * 2 for k in p.ORDERS}
    checks = {
        k: [[{n: {"pass": True} for n in p.OPS} for t in range(2)] for _ in range(2)]
        for k in p.ORDERS
    }
    data = {
        k: [
            {
                a: {
                    n: np.zeros((96, 2))
                    for n in ("native", "gap", "left", "right", "left_gap", "right_gap")
                }
                for a in r.ARMS
            }
            for _ in range(2)
        ]
        for k in p.ORDERS
    }
    tests = {k: {"pass": True} for k in r.terms(data)}
    assert len(tests) == 544 and p.FAMILY == 2048
    assert all(r.verdict(gates, checks, tests).values())
    k = "ends.1.0.changed.last.reassign.wins"
    tests[k]["pass"] = False
    verdict = r.verdict(gates, checks, tests)
    assert not verdict["0.bound.last"] and not verdict["0.both"]
    assert verdict["0.bound.first"] and verdict["1.both"]
    del tests[k]
    with pytest.raises(ValueError, match="missing contrasts"):
        r.verdict(gates, checks, tests)


def test_all_selected_source_letters_against_independent_recount():
    result = json.loads((p.ROOT / "pivot-permute.json").read_text())
    assert result == r.main()
    records, _, _ = r.read(p.ROOT)
    for g, group in enumerate(p.GROUPS):
        pairs = p.panels()[g]
        block = result["cohorts"][group]
        for i, mode in enumerate(p.ORDERS):
            offset = 192 * g + 96 * i
            rows = records[offset : offset + 96]
            for role in (0, 1):
                for t in (0, 1):
                    for n, op in enumerate(p.OPS):
                        labels = []
                        for pair, row in zip(pairs, rows, strict=True):
                            original = pair[1 - role]
                            src = p.change(original, mode) if n >= 2 else original
                            selected = src[-1 if n % 2 else 0]
                            z = row["scores"]
                            scores = []
                            for symbol in (
                                pair[role][3 * t],
                                selected,
                                src[0 if n % 2 else -1],
                            ):
                                wanted = ord(symbol) - 33
                                margins = []
                                for a in range(len(r.ARMS)):
                                    pos = 4 * a + 2 * role + t
                                    margins.append(
                                        z["letters"][pos][wanted - 32]
                                        - z["values"][pos][
                                            int(z["top"][pos][0] == wanted)
                                        ]
                                    )
                                scores.append(margins)
                            labels.append(scores)
                        raw = np.array(labels).transpose(1, 2, 0)
                        for metric, y in (
                            ("wins", (raw > 0).astype(int)),
                            ("margin", raw),
                        ):
                            correct, chosen, rival = y
                            index = 2 + 3 * n
                            deltas = {}
                            for key, x in (("loss", -correct), ("gain", chosen)):
                                deltas[key + ".matched"] = np.minimum(
                                    x[index] - x[index + 1], x[index] - x[index + 2]
                                )
                                deltas[key + ".clean"] = x[index] - x[0]
                                deltas[key + ".natural"] = x[index] - x[16]
                            deltas["prefer"] = (
                                chosen[index] - rival[index] - chosen[0] + rival[0]
                            )
                            deltas["cue"] = (
                                chosen[index] - chosen[index + 3 * (-1 if n % 2 else 1)]
                            )
                            if mode == "ends":
                                deltas["reassign"] = (
                                    chosen[index]
                                    - chosen[index + 6 * (-1 if n >= 2 else 1)]
                                )
                            for k, x in deltas.items():
                                test = block["tests"][
                                    f"{mode}.{role}.{t}.{op}.{k}.{metric}"
                                ]
                                assert abs(test["mean"] - x.mean()) < 1e-8
                                np.testing.assert_allclose(
                                    test["panels"], x.reshape(4, 24).mean(1), atol=1e-8
                                )
