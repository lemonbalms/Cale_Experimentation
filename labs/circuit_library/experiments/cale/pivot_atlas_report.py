"""Reconstruct the held-out comparisons and test only preregistered score contrasts."""

import json
import re

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_atlas as p
from experiments.cale import pivot_rescue_report as prev
from experiments.cale.causal_stats import check

I = {v: k for k, v in enumerate(p.ARMS)}
BANK = {
    "conditional": ("edit", "head_control", "share", "share_control"),
    "free": ("free", "free_share"),
    "local": ("local", "local_control"),
    "transfer": ("code", "code_control", "reverse", "code_reverse"),
    "alignment": ("remove", "remove_control"),
}


def valid_code(code):
    for key in ("input", "unit"):
        check(re.fullmatch("[a-f0-9]{64}", code[key]), "code digest")
    norms = np.asarray(code["norms"])
    cos = np.asarray(code["cos"])
    check(
        norms.shape == (8, 2)
        and np.isfinite(norms).all()
        and (norms > 0).all()
        and np.isclose(norms[:, 0].mean(), code["length"], rtol=1e-6, atol=1e-9),
        "length",
    )
    check(
        cos.shape == (2, 8, 8)
        and np.isfinite(cos).all()
        and np.allclose(cos.transpose(0, 2, 1), cos, atol=1e-5)
        and np.allclose(np.diagonal(cos, axis1=1, axis2=2), 1, atol=1e-4)
        and (abs(cos) < 1.0001).all(),
        "cosines",
    )


def validate(record, code, baseline):
    prev.validate(record)
    for k, v in record["scores"].items():
        check(baseline[k] == v[:4], "grid baseline")
    if record["item"] < 96:
        check("readout" not in record and "stats" not in record, "calibration readout")
        return
    post = record["readout"]
    prev.screen.validate(post)
    for k, v in post.items():
        for j, src in ((0, 0), (1, 1), (2, 11), (3, 2), (5, 12), (14, 1), (15, 0)):
            check(
                v[4 * j : 4 * j + 4] == record["scores"][k][4 * src : 4 * src + 4],
                "readout replay",
            )
    a = record["stats"]
    local, scale, proj = (np.asarray(a[k]) for k in ("local", "lengths", "projection"))
    raw, cos, factor = (np.asarray(a[k]) for k in ("unadjusted", "cos", "scale"))
    check(
        local.shape == (4, 3)
        and scale.shape == (3, 4)
        and proj.shape == (2, 4)
        and raw.shape == cos.shape == factor.shape == scale.shape
        and all(np.isfinite(z).all() for z in (local, scale, proj, raw, cos, factor))
        and (raw >= 0).all()
        and (scale >= 0).all()
        and (abs(cos) <= 1.00001).all()
        and (factor > 0).all()
        and (factor <= 2).all()
        and np.array_equal(scale[factor == 1], raw[factor == 1])
        and (
            np.abs(scale - code["length"]) <= np.abs(raw - code["length"]) + 1e-6
        ).all()
        and (local > 0).all()
        and (
            np.abs(local[:, 2] - local[:, 0])
            <= np.abs(np.array(a["local_report"]["unadjusted"]) - local[:, 0]) + 1e-6
        ).all(),
        "directions",
    )
    auxiliary = a["local_report"]
    check(
        all(
            np.shape(auxiliary[k]) == (4,) and np.isfinite(auxiliary[k]).all()
            for k in ("lengths", "cos", "scale", "unadjusted")
        )
        and np.array_equal(auxiliary["lengths"], local[:, 2])
        and np.max(np.abs(auxiliary["cos"])) <= 1.00001
        and min(auxiliary["scale"]) > 0
        and max(auxiliary["scale"]) <= 2,
        "local direction",
    )
    check(
        np.allclose(local[:, :2], np.array(record["shared"][-1][1][:2]).T, atol=1e-5)
        and (np.abs(proj) <= local[:, 0] + 1e-5).all(),
        "projection",
    )


def load(root):
    spec = p.spec()
    check(spec == preflight.read(root / "pivot-atlas-inputs.json"), "input freeze")
    hashes = {}
    records = {}
    native = {}
    code = None
    calibration = None
    ref = preflight.read(p.ROOT / "pivot-350/carry-0.json")["fit"][2]["columns"]
    for job in range(3):
        run = prev.screen.raw.read(root / f"pivot-376/atlas-{job}.json", hashes)
        ids = p.assigned(job)
        check(
            run["meta"] == spec
            and run["dose_rule"] == lab_plan.digest(p.DOSE)
            and run["local_rule"] == lab_plan.digest(p.LOCAL_DOSE)
            and run["assigned"] == ids
            and run["job"] == job
            and re.fullmatch("[a-f0-9]{64}", run["tokens"])
            and run["permutation_layers"] == 40
            and run["checkpoint"] == {"columns": ref},
            "worker",
        )
        valid_code(run["code"])
        code = code or run["code"]
        check(code == run["code"], "calibration reproducibility")
        check(len(run["natural"]) == 14, "batch count")
        for b in run["natural"]:
            prev.screen.validate(b)
        for n, key in enumerate(ids):
            j = n % 16
            b = run["natural"][n // 16]
            quartet = {k: v[4 * j : 4 * j + 4] for k, v in b.items()}
            check(
                key not in native or (key < 96 and native[key] == quartet),
                "duplicate cohort",
            )
            native[key] = quartet
        expected = [(k, s) for k in ids for s in (1, 2, 3)]
        for (key, s), rec in zip(expected, run["records"], strict=True):
            check(rec["item"] == key and rec["shift"] == s, "assignment")
            validate(rec, code, native[key])
            if key >= 96:
                records[key, s] = rec
        fingerprint = lab_plan.digest(run["records"][:288])
        calibration = calibration or fingerprint
        check(calibration == fingerprint, "repeated calibration")
    check(len(records) == 1152 and len(native) == 480, "coverage")
    return spec, hashes, code, calibration, native, records


def contrasts(y):
    share = y["edit"] - y["drop"]
    return {
        "edit": y["edit"],
        "head_control": y["edit"] - y["control"],
        "share": share,
        "share_control": share - (y["control"] - y["control.drop"]),
        "free": y["free"],
        "free_share": y["free"] - y["free.drop"],
        "local": y["local"],
        "local_control": y["local"] - y["local.control"],
        "code": y["code"],
        "code_control": y["code"] - y["code.control"],
        "reverse": -y["reverse"],
        "code_reverse": y["code"] - y["reverse"],
        "remove": y["edit"] - y["remove"],
        "remove_control": y["remove.control"] - y["remove"],
    }


def by_group(words, records, ids, length):
    # [stem, rotation, readout, recipient, category]
    items = [[records[i, s] for s in (1, 2, 3)] for i in ids]

    def field(k):
        a = np.asarray([[r["readout"][k] for r in group] for group in items])
        return a.reshape(96, 3, 16, 4, -1)

    letters = field("letters")
    top = field("top")
    values = field("values")
    labels = np.array([[ord(w[-1]) - 65 for w in row] for row in words])
    donors = np.stack([np.roll(labels, -s, axis=1) for s in (1, 2, 3)], axis=1)
    donor = np.take_along_axis(letters, donors[:, :, None, :, None], axis=-1)[..., 0]
    true = np.take_along_axis(letters, labels[:, None, None, :, None], axis=-1)[..., 0]
    total = sum(
        np.take_along_axis(letters, labels[:, None, None, j, None, None], axis=-1)[
            ..., 0
        ]
        for j in range(4)
    )
    relative = (3 * donor - total + true) / 2
    response = relative - relative[:, :, :1]
    # The same clean path must appear for all rotations. Top scores are over the entire vocabulary.
    strict = values[..., 0] > values[..., 1]
    got = top[..., 0] == labels[:, None, None, :] + 32
    won = got & strict
    lead = true - np.where(got, values[..., 1], values[..., 0])
    check(np.array_equal(lead > 0, won), "correct gap")
    scores = response.mean((1, 3))
    y = {k: scores[:, j] for j, k in enumerate(p.ARMS)}
    per_letter = {}
    for a in sorted(set(labels[0])):
        mask = labels == a
        w = won[:, 0, 0][mask]
        v = lead[:, 0, 0][mask]
        blocks = w.reshape(4, 24).sum(1)
        gaps = v.reshape(4, 24).mean(1)
        per_letter[chr(int(a) + 65)] = {
            "wins": int(w.sum()),
            "blocks": blocks.tolist(),
            "mean_lead": gaps.tolist(),
            "pass": bool(w.sum() >= 80 and min(blocks) >= 17 and min(gaps) > 0),
        }
    terms = {k + ".margin": (v, 0) for k, v in contrasts(y).items()}
    check(len(terms) * 2 * 2 <= 512, "multiplicity")
    tests = trio_stats.evaluate(terms, family=512)
    error = max(
        float(np.max(abs(np.asarray(row["stats"]["lengths"]) / length - 1)))
        for group in items
        for row in group
    )
    local = np.array([row["stats"]["local"] for group in items for row in group])
    local_error = float(np.max(abs(local[:, :, 2] / local[:, :, 0] - 1)))
    qualified = (
        all(v["pass"] for v in per_letter.values()) and max(local_error, error) <= 0.03
    )
    verdict = {
        k: qualified and all(tests[v + ".margin"]["pass"] for v in keys)
        for k, keys in BANK.items()
    }
    verdict["alignment"] &= verdict["transfer"]
    cases = []
    for n, quartet in enumerate(words):
        for j, w in enumerate(quartet):
            cases.append(
                {
                    "word": w,
                    "donors": "".join(chr(65 + int(x)) for x in donors[n, :, j]),
                    "response": response[n, :, :, j].T.tolist(),
                    "lead": lead[n, :, :, j].T.tolist(),
                    "winner": np.where(
                        strict[n, :, :, j], top[n, :, :, j, 0], -1
                    ).T.tolist(),
                }
            )

    def detail(j):
        active = won[:, :, j]
        gained = active & ~won[:, :, 0]
        lost = ~active & won[:, :, 0]
        return {
            "correct": int(active.sum()),
            "ties": int((~strict[:, :, j]).sum()),
            "gained": int(gained.sum()),
            "lost": int(lost.sum()),
            "gained_distinct": int(gained.any(1).sum()),
            "lost_distinct": int(lost.any(1).sum()),
            "gained_all": int(gained.all(1).sum()),
            "lost_all": int(lost.all(1).sum()),
            "stems_gained": int(gained.any((1, 2)).sum()),
            "stems_lost": int(lost.any((1, 2)).sum()),
            "ever_changed": int(
                (
                    (top[:, :, j, :, 0] != top[:, :, 0, :, 0])
                    | (strict[:, :, j] != strict[:, :, 0])
                )
                .any(1)
                .sum()
            ),
            "mean_lead": float(lead[:, :, j].mean()),
        }

    return {
        "qualified": qualified,
        "max_injection_error": error,
        "max_local_error": local_error,
        "native": per_letter,
        "tests": tests,
        "verdict": verdict,
        "mean": {k: float(v.mean()) for k, v in y.items()},
        "outcome": {a: detail(j) for j, a in enumerate(p.ARMS)},
        "cases": cases,
    }


def calibration_report(groups, native):
    unique = {}
    for key, words in enumerate(groups):
        for j, word in enumerate(words):
            score = {k: v[j] for k, v in native[key].items()}
            check(unique.setdefault(word, score) == score, "calibration baseline moved")
    check(len(unique) == 320, "source coverage")
    result = {}
    for label in ("N", "other"):
        subset = [(w, d) for w, d in unique.items() if (w[-1] == "N") == (label == "N")]
        result[label] = {
            "n": len(subset),
            "correct": sum(
                d["top"][0] == ord(w[-1]) - 33 and d["values"][0] > d["values"][1]
                for w, d in subset
            ),
            "ties": sum(d["values"][0] == d["values"][1] for _, d in subset),
        }
    return result


def main(root=p.ROOT):
    spec, hashes, code, calibration, native, records = load(root)
    panels = p.panels()
    cohorts = {}
    for j, label in enumerate("AB"):
        cohorts[label] = {}
        for g, k in enumerate(p.FAMILIES):
            start = 96 + j * 192 + g
            cohorts[label][k] = by_group(
                panels[1 + j][g::2],
                records,
                range(start, start + 192, 2),
                code["length"],
            )
    groups = [v for d in cohorts.values() for v in d.values()]
    errors = {}
    for key in ("dose", "local", "lengths"):
        if key == "lengths":
            mismatch = [
                abs(np.array(row["stats"]["lengths"]) / code["length"] - 1).max()
                for row in records.values()
            ]
        else:
            doses = np.array(
                [
                    (row if key == "dose" else row["stats"])[key]
                    for row in records.values()
                ]
            )
            mismatch = abs(doses[:, :, 2] / doses[:, :, 0] - 1)
        errors[key] = float(np.max(mismatch))
    raw, real, cos, mults = [
        np.array([row["stats"][k] for row in records.values()])
        for k in ("unadjusted", "lengths", "cos", "scale")
    ]
    before, after = (abs(x / code["length"] - 1) for x in (raw, real))
    local = np.array([row["stats"]["local"] for row in records.values()])
    local_cos, local_raw = [
        np.array([row["stats"]["local_report"][k] for row in records.values()])
        for k in ("cos", "unadjusted")
    ]
    ldiff = abs(local_raw / local[:, :, 0] - 1)
    return {
        "spec": spec,
        "hashes": hashes,
        "calibration": calibration,
        "calibration_originals": calibration_report(panels[0], native),
        "code": code,
        "errors": errors,
        "local_dose": {
            "rule": lab_plan.digest(p.LOCAL_DOSE),
            "n": int(ldiff.size),
            "nominal_error_max": float(ldiff.max()),
            "nominal_over": int((ldiff > 0.03).sum()),
            "adjusted_over": int(
                (abs(local[:, :, 2] / local[:, :, 0] - 1) > 0.03).sum()
            ),
            "cosine_min": float(local_cos.min()),
        },
        "dose": {
            "rule": lab_plan.digest(p.DOSE),
            "n": int(raw.size),
            "raw_max": float(before.max()),
            "raw_over": int((before > 0.03).sum()),
            "adjusted_max": float(after.max()),
            "adjusted_over": int((after > 0.03).sum()),
            "cosine_min": float(cos.min()),
            "cosine_median": float(np.median(cos)),
            "scale_min": float(mults.min()),
            "scale_max": float(mults.max()),
        },
        "recorded_conditions": p.ARMS,
        "eligible": all(g["qualified"] for g in groups),
        "replicated": {k: all(g["verdict"][k] for g in groups) for k in BANK},
        "cohorts": cohorts,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
