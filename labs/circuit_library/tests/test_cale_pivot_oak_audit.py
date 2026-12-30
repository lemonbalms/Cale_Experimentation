"""Recreate ordered evidence and conditional selection from raw score rows."""

import hashlib
import json

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_oak as p

TOKENS = [
    "1c116097404afcb17bf5a11b626dfbded56d8e984460d90a79fe70bbfc9b194a",
    "573a2c67318e5780016731b36b781129f72ab97b24712d19149680dc1a7fbb71",
    "a5bea0b7b2beb6204584292f3c402ed68f76505c1f0b48fa31aa0968cb30c992",
]


class Trials:
    def __init__(self, raw, i, j):
        self.records = []
        panel = p.PANELS[i // 8]
        self.alt = ord(panel[1 - j]) - 33
        self.answers = []
        for n, (x, y) in enumerate(p.pairs()[96 * (i // 8) : 96 * (i // 8 + 1)]):
            offset = int(x[-1] != panel[j])
            word = (x, y)[offset]
            assert word[-1] == panel[j]
            self.records.append((raw[n % 3]["rows"][i], n // 3 * 2 + offset))
            self.answers.append(ord(word[-1 if i % 2 else 0]) - 33)
        self.answers = np.array(self.answers)
        self.ok = self.winner(p.NATIVE, "native") == self.answers

    def y(self, k, q, e="original"):
        return np.array([r["readout"][k][q][e][n] for r, n in self.records])

    def winner(self, *a):
        y = self.y(*a)
        return np.where(y[:, 7] == y[:, 8], -1, y[:, 5])

    def c(self, *a):
        return self.y(*a)[:, 2]

    def gap(self, *a):
        z = self.y(*a)
        return z[:, 2] - z[:, 0]

    def signal(self, k, q, e="original"):
        return self.gap(k, q, e) - self.gap(k, "drop", e)

    def effect(self, k, q, e="protected"):
        return self.signal(k, q) - self.signal(k, q, e)

    def raw(self, k, q, e="protected"):
        return self.c(k, q) - self.c(k, q, e)

    def back(self, k, q, e="original"):
        return (
            self.ok
            & (self.winner(k, "drop") == self.alt)
            & (self.winner(k, q, e) == self.answers)
        )


def compare(a, b, k, z):
    raw = {}

    def save(name, x):
        for key, u in [("more", x), ("less", -x)]:
            label = name + "." + key
            audit_sign(z["tests"][label], u > 0, u < 0, 16384)
            raw[label] = z["tests"][label]["pass"]

    v = a.signal(k, "pair")
    save("pair", v)
    save("pair.first", v - abs(b.signal(k, "pair")))
    save("pair.other", v - a.signal(k, "other"))
    save("rescue", a.back(k, "pair").astype(int) - a.back(k, "other"))
    for q in ("other", "live", "direct"):
        save(q, a.signal(k, q))
    save("direct.pair", a.signal(k, "direct") - v)
    for q in ("s0", "s3"):
        save("pair." + q, v - a.signal(k, q))
    for q in ("pair", "other", "live", "direct"):
        atten = a.effect(k, q)
        prefix = "attenuate." + q
        save(prefix, atten)
        save(prefix + ".first", atten - abs(b.effect(k, q)))
        for side in ("minus", "plus"):
            save(prefix + ".input." + side, atten - abs(a.effect(k + "." + side, q)))
            save(prefix + ".decoder." + side, atten - abs(a.effect(k, q, side)))
        save("half." + q, atten - a.effect(k, q, "half"))
        save("reverse." + q, -a.effect(k, q, "amplify"))
    save("attenuate.diff", a.effect(k, "pair") - a.effect(k, "other"))
    loss = a.raw(k, "live")
    save("raw", loss)
    save("raw.native", loss - abs(a.raw(p.NATIVE, "native")))
    covered = a.back(k, "live")
    harmed = covered & ~a.back(k, "live", "protected")
    save("loss", harmed.astype(int))
    for side in ("plus", "minus"):
        save("raw.input." + side, loss - abs(a.raw(k + "." + side, "live")))
        save("raw.decoder." + side, loss - abs(a.raw(k, "live", side)))
        save("loss." + side, harmed.astype(int) - (covered & ~a.back(k, "live", side)))
    changed = (
        (a.winner(k, "live") == a.answers).astype(int)
        - (a.winner(k, "live", "protected") == a.answers)
    ) * a.ok
    save("raw.flip", changed)
    assert z["tests"].keys() == raw.keys()
    return len(raw)


def test_rebuild_held_out_interventions_from_per_item_scores():
    result = json.loads((p.ROOT / "pivot-oak.json").read_bytes())
    assert result["tokens"] == TOKENS
    manifest = (json.dumps(result["calibration"], indent=2) + "\n").encode()
    assert hashlib.sha256(manifest).hexdigest() == (
        "46929c8acaff2583789d038fb93e692eaa85328499dfb3f47abd1ecd7f032c26"
    )
    jobs = [
        json.loads((p.ROOT / f"pivot-453/oak-{j}.json").read_bytes()) for j in range(3)
    ]
    assert [q["tokens"] for q in jobs] == TOKENS
    checked = 0
    for i in range(1, 24, 2):
        key = ".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))
        frame = result["frames"][key]
        protected = True
        for j in (0, 1):
            last, first = [Trials(jobs, n, j) for n in (i, i - 1)]
            for task, trial in enumerate((last, first)):
                for e, summary in frame["baseline"][task].items():
                    y = trial.c(p.NATIVE, "native", e)
                    delta = y - trial.c(p.NATIVE, "native")
                    kept = int(
                        (
                            trial.ok
                            & (trial.winner(p.NATIVE, "native", e) == trial.answers)
                        ).sum()
                    )
                    assert kept == summary["held"][j]
                    assert summary["mae"][j] == abs(delta).mean()
                    if e in ("protected", "plus", "minus"):
                        protected &= (
                            kept >= 0.95 * int(trial.ok.sum())
                            and abs(delta).mean() <= 0.5
                        )
                for k in p.SOURCES:
                    data = frame["readings"][k][task]
                    risk = trial.ok & (trial.winner(k, "drop") == trial.alt)
                    assert data["recovery"]["risk"][j] == risk.sum()
                    for q, edits in data["states"].items():
                        for e, row in edits.items():
                            y = trial.y(k, q, e)
                            assert row["gap"][j] == (y[:, 2] - y[:, 0]).mean()
                            assert (
                                row["wins"][j]
                                == (trial.winner(k, q, e) == trial.answers).sum()
                            )
                            lead = y[
                                np.arange(96), np.minimum(4, trial.answers - 32)
                            ] - np.where(y[:, 5] == trial.answers, y[:, 8], y[:, 7])
                            assert row["lead"][j] == lead.mean()
                            if q != "drop":
                                assert (
                                    trial.signal(k, q, e).mean()
                                    == data["delta"][q][e][j]
                                )
                        if q != "drop":
                            assert (
                                trial.back(k, q).sum()
                                == data["recovery"]["original"][q][j]
                            )
                    if k in p.SWAPS:
                        joint = (
                            trial.back(k, "pair")
                            & ~trial.back(k, "s0")
                            & ~trial.back(k, "s3")
                        )
                        assert joint.sum() == data["recovery"]["joint_only"][j]
                        live = trial.back(k, "live")
                        for e, n in data["recovery"]["live_retained"].items():
                            assert n[j] == (live & trial.back(k, "live", e)).sum()
            for k in p.SWAPS:
                checked += compare(last, first, k, frame["contrasts"][k][j])
        assert protected == frame["preserved"]
    assert checked == result["count"] == 5088


def test_fail_closed_on_changed_restoration_and_orthogonal_control():
    import copy

    import pytest

    from experiments.cale import pivot_oak_data as d

    job = json.loads((p.ROOT / "pivot-453/oak-0.json").read_bytes())
    row = job["rows"][0]
    d.validate(row, 0)
    copy_info = copy.deepcopy(row["calibration"])
    copy_info["along"][5] = copy_info["projection"]
    assert not d.geometry(copy_info)["matched"]
    row["readout"]["core"]["pair"]["restore"][0][2] += 1
    with pytest.raises(ValueError, match="component restoration"):
        d.validate(row, 0)
