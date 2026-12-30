"""Post hoc inspection of losses under the original unperturbed inputs."""

import json

from experiments.cale import pivot_larch as p


def test_failures_and_partial_dose_against_the_previous_letter():
    losses = []
    total = 0
    held = 0
    pairs = p.pairs()
    for j in range(3):
        job = json.loads((p.ROOT / f"pivot-461/larch-{j}.json").read_bytes())
        for i, row in enumerate(job["rows"]):
            panel = i // 8
            words = [
                w for pair in pairs[96 * panel + j : 96 * (panel + 1) : 3] for w in pair
            ]
            scores = row["readout"][p.NATIVE]["native"]
            for n, w in enumerate(words):
                correct = ord(w[-1 if i % 2 else 0]) - 33

                def margin(edit, n=n, correct=correct, scores=scores):
                    y = scores[edit][n]
                    if y[5] == correct:
                        return y[-2] - y[-1]
                    return y[min(correct - 32, 4)] - y[-2]

                total += 1
                if margin("original") <= 0:
                    continue
                held += 1
                assert margin("half") > 0
                if margin("protected") > 0:
                    continue
                assert correct == 34 and i % 2
                rival = ord(w[-2]) - 33
                for key in ("original", "protected", "half", "plus", "minus"):
                    assert set(scores[key][n][5:7]) == {correct, rival}
                assert margin("plus") > 0 and margin("minus") > 0
                losses.append(
                    (w, i, margin("original"), margin("half"), margin("protected"))
                )
    assert (total, held) == (4608, 4569)
    assert sorted(losses) == [
        ("LTJZFC", 11, 1.0, 0.375, -0.125),
        ("REQNXC", 9, 0.25, 0.125, -0.125),
        ("ZEFSYC", 15, 0.625, 0.375, 0.0),
    ]
