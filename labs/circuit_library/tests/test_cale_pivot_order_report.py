import json

import pytest

from experiments.cale import pivot_order as p
from experiments.cale import pivot_order_report as r


def test_unequal_vocabulary_wins_and_ties():
    batch = {
        "letters": [[3.0, 1.0] + [0.0] * 24, [0.0] * 26],
        "top": [[32, 33], [90, 91]],
        "values": [[3.0, 1.0], [2.0, 2.0]],
    }
    z = r.decode(["DCAB"], [batch])
    assert z["alpha"]["native"].tolist() == [[1, 0]]
    assert z["a"]["gap"].tolist() == [[2, -2]]
    assert z["position"]["native"].tolist() == [[0, 0]]
    batch["letters"][1][0] = 3
    with pytest.raises(ValueError, match="vocab"):
        r.decode(["DCAB"], [batch])


def test_order_scores_rebuilt_from_top_two_and_letter_alternatives(tmp_path):
    expected = json.loads((p.ROOT / "pivot-order.json").read_text())
    assert expected == r.main()
    for j in range(3):
        file = p.ROOT / f"pivot-318/order-{j}.json"
        obj = json.loads(file.read_text())
        for group, words in enumerate(obj["words"]):
            for offset, label in enumerate(obj["formats"]):
                data = obj["scores"][group * len(obj["formats"]) + offset]
                scores = expected["cohorts"][str(318 + group)]["scores"][label]
                for target in scores:
                    for side in range(2):
                        wins = sum(
                            data["values"][2 * k + side][0]
                            > data["values"][2 * k + side][1]
                            and data["top"][2 * k + side][0]
                            == ord(
                                (
                                    word
                                    if target == "position"
                                    else "".join(sorted(word))
                                )[3 * side]
                                if target in ("position", "alpha")
                                else target.upper()
                            )
                            - 33
                            for k, word in enumerate(words)
                        )
                        scores[target]["native"][side] -= wins
    for g in expected["cohorts"].values():
        for row in g["scores"].values():
            assert all(v["native"] == [0, 0] for v in row.values())
    obj["job"] = 0
    (tmp_path / "pivot-318").mkdir()
    (tmp_path / "pivot-318/order-0.json").write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="changed job"):
        r.read(tmp_path)
