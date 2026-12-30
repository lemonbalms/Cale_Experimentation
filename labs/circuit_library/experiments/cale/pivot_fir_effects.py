"""Analyze cue dependence before multiplication and unedited correct-answer repair."""

import numpy as np

from experiments.cale import pivot_beech_effects as e
from experiments.cale import pivot_fir as p
from experiments.cale import pivot_fir_data as data
from experiments.cale.causal_stats import check

SPLIT = (("act", "up"), ("direct", "attention"))


def transitions(clean, live, after):
    """Eight mutually exclusive paths, indexed by clean, perturbed and repaired wins."""
    a, b, c = (np.asarray(v) > 0 for v in (clean, live, after))
    pattern = a.astype(int) * 4 + b.astype(int) * 2 + c.astype(int)
    counts = np.bincount(pattern, minlength=8)
    n = [int(x) for x in counts]
    check(len(a) == sum(n), "strict outcome partition")
    return {
        "paths": n,
        "clean": sum(n[4:]),
        "live": n[2] + n[3] + n[6] + n[7],
        "after": n[1] + n[3] + n[5] + n[7],
        "initial_errors": sum(n[:4]),
        "previously_wrong_now_right": n[1] + n[3],
        "induced": n[4] + n[5],
        "recovered": n[5],
        "unrecovered": n[4],
        "new_losses": n[2] + n[6],
        "lost_previously_correct": n[6],
        "new_wins": n[1] + n[5],
        "after_ties": int((np.asarray(after) == 0).sum()),
    }


def opportunity(clean, live, *, family=p.FAMILY):
    """Diagnostic bound only. Each new strict win requires an existing error."""

    def bound(errors):
        count = int(errors.sum())
        blocks = errors.reshape(4, 24).sum(1).tolist()
        return {
            "errors": count,
            "blocks": blocks,
            "best_p": 2.0**-count,
            "possible": bool(2.0**-count < 0.025 / family and min(blocks) > 0),
        }

    return {"any": bound(live <= 0), "induced": bound((clean > 0) & (live <= 0))}


def order(a, b, c, d):
    # a=self, b=swap first input, c=swap second input, d=swap both.
    left = ((a - b) + (c - d)) / 2
    right = ((a - c) + (b - d)) / 2
    check(np.array_equal(left + right, a - d), "summed contributions")
    return left, right


def judge(v, valid, rotations=None, rival=None, row=False):
    """Compare signed change to absolute controls on the same stem."""
    center, plus, minus = v[:3]
    rivals = {"up.plus": plus, "up.minus": minus}
    if rotations is not None:
        rivals.update({"write." + k: x for k, x in rotations.items()})
    if rival is not None:
        rivals["competing"] = rival
    if row:
        rivals.update({"row.plus": v[3], "row.minus": v[4]})
    return e.contrasts(center, rivals, valid, p.FAMILY)


def column(triple, metric):
    if metric == "S":
        return np.vstack((triple[:, :, 0], triple[0, :, 5:7].T))
    return triple[:, :, e.METRICS.index(metric)]


class Frame:
    def __init__(self, jobs, i, truth, valid):
        self.i = i
        self.jobs = jobs
        self.valid = valid
        self.truth = truth
        self.start = data.baselines(jobs, i)
        self.values = {}
        self.tests = {}
        self.gates = {}
        self.effects = {}
        self.outcomes = {}
        self.channels = {}

    def read(self, *keys):
        return data.read(self.jobs, self.i, *keys)

    def scores(self, *keys):
        return e.metrics(self.read(*keys)[:, 1], self.truth)

    def collect(self, name, paths, origins, transfer=None):
        rotations = {}
        gate = self.gates[name] = {}
        before = origins[0]
        ok = self.valid
        if transfer is not None:
            gate["transfer"] = transfer
            ok &= transfer["matched"]
        if name != "z0m0":
            gram = self.read(*paths[0], "gram")
            gate["rotation"] = data.D.r.turns(gram)["group"]
            ok &= gate["rotation"]["matched"]
            for side in e.NULLS:
                rotations[side] = self.scores(*paths[0], "rotated", side) - before
        gate["valid"] = bool(ok)
        triple = np.stack(
            [self.scores(*k, "logits") - x for k, x in zip(paths, origins, strict=True)]
        )
        self.effects[name] = triple
        for j, metric in enumerate(e.METRICS):
            self.test(
                name + "." + metric,
                column(triple, metric),
                ok,
                rotations={s: v[:, j] for s, v in rotations.items()},
                row=metric == "S",
            )
        return triple[0] + before

    def test(self, key, v, valid, **kwargs):
        check(key not in self.tests, "unique comparison")
        self.tests[key] = judge(v, valid, **kwargs)
        self.values[key] = v[0]

    def cells(self):
        for b, f in p.CELLS:
            name = b + "." + f
            path = ("cells", name)
            origin = self.scores(*path, "base")
            for q in data.SIDE:
                tag = name + "." + q
                keys = [(*path, q + "." + k) for k in p.SOURCES]
                donor = self.i if q == "self" else self.i ^ 1
                shifted = data.read(self.jobs, donor, "changes", "pulse")[..., :2]
                match = data.transfer(
                    self.start[b],
                    self.start[q],
                    shifted,
                    self.read(*keys[0], "inputs"),
                    f,
                )
                self.collect(tag, keys, [origin] * 3, match)
                if f == "pair":
                    continue
                j = p.IDS.index(int(f))
                change = (
                    np.stack([self.read(*k, "product")[:, 1, j] for k in keys])
                    - data.multiply(self.start[b])[:, 1, j]
                )
                self.channels[tag] = change
                self.test(tag + ".P", change, self.valid and match["matched"])

    def decompose(self):
        # Orient as first-question baseline minus last-question baseline.
        direction = 1 if self.i % 2 == 0 else -1
        for q in data.SIDE:
            for f, metrics in (("82", ("P", "S", "C")), ("pair", ("S", "C"))):
                for left, right in SPLIT:
                    keys = [
                        b + "." + f + "." + q for b in ("self", left, right, "other")
                    ]
                    ok = self.valid and all(
                        self.gates[k]["transfer"]["matched"] for k in keys
                    )
                    for metric in metrics:
                        inputs = [
                            self.channels[k]
                            if metric == "P"
                            else column(self.effects[k], metric)
                            for k in keys
                        ]
                        a, b = order(*inputs)
                        for part, v, other in ((left, a, b), (right, b, a)):
                            tag = "part." + part + "." + f + "." + q + "." + metric
                            self.test(
                                tag,
                                direction * v,
                                ok,
                                rival=other[0],
                                row=metric == "S",
                            )

    def repairs(self):
        clean = self.scores("native")
        origins = [self.scores("repair", k, "z0m0", "logits") for k in p.SOURCES]
        self.ceiling = opportunity(clean[:, 3], origins[0][:, 3])
        for arm in p.REPAIR:
            changed = self.collect(
                arm, [("repair", k, arm) for k in p.SOURCES], origins
            )
            self.outcomes[arm] = transitions(
                clean[:, 3], origins[0][:, 3], changed[:, 3]
            )
        check(
            np.array_equal(origins[0] + self.effects["z3m3"][0], clean),
            "terminal recovery",
        )
        self.values["clean.margin"] = clean[:, 3]
        self.values["live.margin"] = origins[0][:, 3]
        # Descriptive Shapley decomposition in the full four-input cube.
        for j, key in enumerate((0, 1, 2, 3)):
            part = 0
            for mask in range(16):
                if mask & (1 << j):
                    continue

                def vertex(m):
                    return self.effects[f"z{m % 4}m{m // 4}"][0]

                count = mask.bit_count()
                part = part + (vertex(mask | (1 << j)) - vertex(mask)) * (
                    3 if count in (0, 3) else 1
                )
            for k, metric in enumerate(e.METRICS):
                self.values["share." + str(key) + "." + metric] = part[:, k] / 12
        for k, metric in enumerate(e.METRICS):
            total = sum(self.values[f"share.{j}." + metric] for j in range(4))
            check(
                np.allclose(total, self.effects["z3m3"][0, :, k], atol=1e-12, rtol=0),
                "all edge orders",
            )

    def run(self):
        self.cells()
        self.decompose()
        self.repairs()
        return {
            "valid": self.valid,
            "gates": self.gates,
            "comparisons": self.tests,
            "behavior": self.outcomes,
            "opportunity": self.ceiling,
        }, self.values
