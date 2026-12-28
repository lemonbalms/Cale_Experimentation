"""Freeze the independent panel and per-expert matched random draws before inference."""

import argparse
import hashlib
import os
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.cale import cross_masks, full, preflight, protocol
from experiments.cale import lab_plan as lab

# Geography pairs, cross-checked against the references in REPLICATION.md.
COUNTRIES = """Andorra|Andorra la Vella
Antigua and Barbuda|Saint John's
Burundi|Gitega
Cape Verde|Praia
Central African Republic|Bangui
Comoros|Moroni
Democratic Republic of the Congo|Kinshasa
Dominica|Roseau
Federated States of Micronesia|Palikir
Grenada|Saint George's
Guatemala|Guatemala City
Guinea-Bissau|Bissau
Ivory Coast|Yamoussoukro
Kiribati|South Tarawa
Kuwait|Kuwait City
Liechtenstein|Vaduz
Malaysia|Kuala Lumpur
Marshall Islands|Majuro
Netherlands|Amsterdam
North Korea|Pyongyang
Palau|Ngerulmud
Papua New Guinea|Port Moresby
Republic of the Congo|Brazzaville
Russia|Moscow
Saint Kitts and Nevis|Basseterre
Saint Lucia|Castries
Saint Vincent and the Grenadines|Kingstown
Samoa|Apia
Saudi Arabia|Riyadh
Seychelles|Victoria
Sierra Leone|Freetown
Solomon Islands|Honiara
South Sudan|Juba
Syria|Damascus
Timor-Leste|Dili
Tonga|Nuku'alofa
Trinidad and Tobago|Port of Spain
Tunisia|Tunis
Turkey|Ankara
Tuvalu|Funafuti
Uganda|Kampala
United Arab Emirates|Abu Dhabi
United Kingdom|London
United States|Washington, D.C.
Vanuatu|Port Vila
Venezuela|Caracas
Zimbabwe|Harare
São Tomé and Príncipe|São Tomé
Djibouti|Djibouti
San Marino|San Marino"""
STATES = """Alabama|Montgomery
Alaska|Juneau
Arizona|Phoenix
Arkansas|Little Rock
California|Sacramento
Colorado|Denver
Connecticut|Hartford
Delaware|Dover
Florida|Tallahassee
Georgia|Atlanta
Hawaii|Honolulu
Idaho|Boise
Illinois|Springfield
Indiana|Indianapolis
Iowa|Des Moines
Kansas|Topeka
Kentucky|Frankfort
Louisiana|Baton Rouge
Maine|Augusta
Maryland|Annapolis
Massachusetts|Boston
Michigan|Lansing
Minnesota|Saint Paul
Mississippi|Jackson
Missouri|Jefferson City
Montana|Helena
Nebraska|Lincoln
Nevada|Carson City
New Hampshire|Concord
New Jersey|Trenton
New Mexico|Santa Fe
New York|Albany
North Carolina|Raleigh
North Dakota|Bismarck
Ohio|Columbus
Oklahoma|Oklahoma City
Oregon|Salem
Pennsylvania|Harrisburg
Rhode Island|Providence
South Carolina|Columbia
South Dakota|Pierre
Tennessee|Nashville
Texas|Austin
Utah|Salt Lake City
Vermont|Montpelier
Virginia|Richmond
Washington|Olympia
West Virginia|Charleston
Wisconsin|Madison
Wyoming|Cheyenne"""
PARENT_COUNT = 2359296
MASK_COUNT = 2005402
TRIAL = "330767f555c672f6b23711fc02b8c8a326c5cdf9a6fc60c8efd18ad24ac0a2cc"
PANEL_SEED = 16422987
REFERENCE = 702
DRAWS = tuple(range(16001, 16031))
NAMES = ("original", "packed", "math", "previous", *(f"draw-{i}" for i in DRAWS))
RULES = {
    "revision": preflight.REVISION,
    "panel_seed": PANEL_SEED,
    "draws": list(DRAWS),
    "previous_seed": REFERENCE,
    "previous_correct": 745,
    "shards": 3,
    "batch": 24,
    "population": "Within the prior packed set, use the exact arithmetic channel count for every layer and expert. No compulsory core.",
    "task": "Five 200-item English four-way tests, 50 keys per letter per subject. New geography pairs in both directions. Shuffle logic distractors.",
    "primary": "Mean of 30 fresh masks minus original on this panel. Pass when the paired one-sided 95% lower bound is strictly above -2 percentage points.",
    "secondary": "Report the mean against 74.5%, packed and arithmetic controls, plus the old seed on the new panel separately. No cherry-picking.",
    "bootstrap": "4000 independent resamples of 30 masks and of items within domains. Resample geography in pairs separately for countries and states. Percentile intervals.",
    "bootstrap_seed": 160897,
    "resamples": 4000,
    "margin_pp": 2,
}


def facts(text):
    return [tuple(line.split("|")) for line in text.splitlines()]


def panel():
    previous = {r["question"] for r in lab.generate()}
    rows = [r for r in lab.generate(seed=PANEL_SEED) if r["panel"] == "test"]
    rng = random.Random(PANEL_SEED)
    pools = [facts(COUNTRIES), facts(STATES)]
    for pool in pools:
        rng.shuffle(pool)
    for row in rows:
        i = int(row["id"].rsplit("-", 1)[1])
        row["id"] = f"rep-{row['group']}-{i:03}"
        row["panel"] = "replication"
        if row["group"] == "capital":
            state = i >= 100
            key = i % 2
            pool = pools[int(state)]
            area, capital = pool[(i % 100) // 2]
            if state:
                question = (
                    f"Which US state has {capital} as its capital?"
                    if key
                    else f"Which city is the state capital of {area}?"
                )
            else:
                question = (
                    f"Which country has {capital} as its capital?"
                    if key
                    else f"Which city is the national capital of {area}?"
                )
            ans = area if key else capital
            options = rng.sample([p[1 - key] for p in pool if p[1 - key] != ans], 3)
            options.insert(row["gold"], ans)
            row.update(
                question=question,
                options=options,
                scope="state" if state else "country",
            )
        elif row["group"] == "logic":
            # Previously the distractors disclosed their relative order.
            gold = row["options"].pop(row["gold"])
            rng.shuffle(row["options"])
            row["options"].insert(row["gold"], gold)
    questions = {r["question"] for r in rows}
    if len(rows) != 1000 or len(questions) != 1000 or questions & previous:
        raise ValueError("repeated prompt")
    for g in lab.DOMAINS:
        counts = np.bincount([r["gold"] for r in rows if r["group"] == g])
        if counts.tolist() != [50] * 4:
            raise ValueError("unbalanced keys")
    if any(len(set(r["options"])) != 4 for r in rows):
        raise ValueError("repeated options")
    return rows


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sources(evidence):
    meta = preflight.read(evidence / "library-report.json")
    if (
        meta["revision"] != preflight.REVISION
        or meta["scores"]["rand_task"]["total"] != RULES["previous_correct"]
    ):
        raise ValueError("different parent")
    result = {}
    with ZipFile(evidence / "library-masks.zip") as z:
        for key in ("packed", "math", "rand_task"):
            data = z.read(key + ".bits")
            if sha(data) != meta["maps"][key]["sha"]:
                raise ValueError("parent mask changed")
            result["previous" if key == "rand_task" else key] = cross_masks.unpack(
                data, protocol.SHAPE
            )
    return result


def validate(masks):
    parent, ref = masks["packed"], masks["math"]
    if (
        set(masks) != set(NAMES[1:])
        or parent.sum() != PARENT_COUNT
        or ref.sum() != MASK_COUNT
    ):
        raise ValueError("mask set or capacity changed")
    expected = ref.sum(-1)
    hashes = {}
    for name, m in masks.items():
        if m.shape != protocol.SHAPE or m.dtype != bool or np.any(m & ~parent):
            raise ValueError("outside the packed parent")
        if name != "packed" and not np.array_equal(m.sum(-1), expected):
            raise ValueError("expert budget differs")
        hashes[name] = sha(cross_masks.packed(m))
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("duplicate draw")
    return hashes


def regenerate(evidence):
    masks = sources(evidence)

    def draw(i):
        return lab.scramble(masks["math"], masks["packed"], i)

    if not np.array_equal(draw(REFERENCE), masks["previous"]):
        raise ValueError("seed 702 differs from its published mask")
    for i in DRAWS:
        masks[f"draw-{i}"] = draw(i)
    return masks


def plan(rows, masks):
    return {"rules": RULES, "panel": lab.digest(rows), "masks": validate(masks)}


def freeze(root, evidence):
    rows = panel()
    masks = regenerate(evidence)
    contract = plan(rows, masks)
    if lab.digest(contract) != TRIAL:
        raise ValueError("trial hash mismatch")
    root.mkdir(parents=True, exist_ok=False)
    for key, m in masks.items():
        (root / (key + ".bits")).write_bytes(cross_masks.packed(m))
    full.dump(root / "questions.json", rows)
    full.dump(root / "plan.json", contract)
    print(
        "FROZEN",
        lab.digest(contract),
        len(rows),
        "items",
        len(NAMES),
        "arms",
        flush=True,
    )


def load(root):
    rows = preflight.read(root / "questions.json")
    contract = preflight.read(root / "plan.json")
    masks = {
        k: cross_masks.unpack((root / (k + ".bits")).read_bytes(), protocol.SHAPE)
        for k in NAMES[1:]
    }
    if rows != panel() or plan(rows, masks) != contract:
        raise ValueError("trial changed")
    return rows, masks, lab.digest(contract)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    freeze(args.root, args.evidence)
