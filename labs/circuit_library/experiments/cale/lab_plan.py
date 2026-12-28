"""Stage 9: preregister deterministic tasks, routing criteria and interventions."""

import argparse
import hashlib
import itertools
import random
from pathlib import Path

import numpy as np

from experiments.cale import cross_masks, full, preflight, protocol, wsp_plan
from experiments.cale.lab_router import DOMAINS, LETTERS, classify, features, text

__all__ = ["DOMAINS", "LETTERS", "classify", "features", "text"]

# Each test fact occurs once forward and once in reverse. Split on facts, not questions.
FACTS = """Japan|Tokyo
Italy|Rome
France|Paris
Canada|Ottawa
Germany|Berlin
Austria|Vienna
Australia|Canberra
Vietnam|Hanoi
Thailand|Bangkok
Spain|Madrid
Kenya|Nairobi
Greece|Athens
Peru|Lima
Sweden|Stockholm
Poland|Warsaw
Afghanistan|Kabul
Albania|Tirana
Algeria|Algiers
Angola|Luanda
Argentina|Buenos Aires
Armenia|Yerevan
Azerbaijan|Baku
Bahamas|Nassau
Bahrain|Manama
Bangladesh|Dhaka
Barbados|Bridgetown
Belarus|Minsk
Belgium|Brussels
Belize|Belmopan
Bhutan|Thimphu
Botswana|Gaborone
Brazil|Brasilia
Bulgaria|Sofia
Burkina Faso|Ouagadougou
Cambodia|Phnom Penh
Cameroon|Yaounde
Chad|N'Djamena
Chile|Santiago
China|Beijing
Colombia|Bogota
Costa Rica|San Jose
Croatia|Zagreb
Cuba|Havana
Cyprus|Nicosia
Czechia|Prague
Denmark|Copenhagen
Dominican Republic|Santo Domingo
Ecuador|Quito
Egypt|Cairo
El Salvador|San Salvador
Eritrea|Asmara
Estonia|Tallinn
Ethiopia|Addis Ababa
Fiji|Suva
Finland|Helsinki
Gabon|Libreville
Georgia|Tbilisi
Ghana|Accra
Guinea|Conakry
Guyana|Georgetown
Haiti|Port-au-Prince
Honduras|Tegucigalpa
Hungary|Budapest
Iceland|Reykjavik
India|New Delhi
Iran|Tehran
Iraq|Baghdad
Ireland|Dublin
Jamaica|Kingston
Jordan|Amman
Kazakhstan|Astana
Kyrgyzstan|Bishkek
Laos|Vientiane
Latvia|Riga
Lebanon|Beirut
Lesotho|Maseru
Liberia|Monrovia
Libya|Tripoli
Lithuania|Vilnius
Madagascar|Antananarivo
Malawi|Lilongwe
Mali|Bamako
Malta|Valletta
Mauritania|Nouakchott
Mauritius|Port Louis
Mexico|Mexico City
Moldova|Chisinau
Mongolia|Ulaanbaatar
Montenegro|Podgorica
Morocco|Rabat
Mozambique|Maputo
Myanmar|Naypyidaw
Namibia|Windhoek
Nepal|Kathmandu
New Zealand|Wellington
Nicaragua|Managua
Niger|Niamey
Nigeria|Abuja
North Macedonia|Skopje
Norway|Oslo
Oman|Muscat
Pakistan|Islamabad
Paraguay|Asuncion
Philippines|Manila
Portugal|Lisbon
Qatar|Doha
Romania|Bucharest
Rwanda|Kigali
Senegal|Dakar
Serbia|Belgrade
Slovakia|Bratislava
Slovenia|Ljubljana
South Korea|Seoul
Tanzania|Dodoma
Uruguay|Montevideo"""
PLACES = [tuple(r.split("|")) for r in FACTS.splitlines()]
NAMES = [
    "Ada",
    "Ben",
    "Cal",
    "Dee",
    "Eli",
    "Fay",
    "Gil",
    "Hal",
    "Ian",
    "Joy",
    "Kay",
    "Leo",
    "Max",
    "Nia",
    "Oli",
    "Pam",
    "Ray",
    "Sue",
    "Tom",
    "Uma",
    "Vic",
    "Wes",
    "Zoe",
]
RULES = {
    "seed": 15731099,
    "format": "four-way, one balanced permutation, one next-token score",
    "domains": DOMAINS,
    "split": [10, 20, 200],
    "common": "three-way intersection within packed BF16",
    "fixed": [
        "original",
        "packed",
        "core",
        "math",
        "capital",
        "sort",
        "no_core",
        "rand_core",
        "rand_task",
        "blend",
        "shuffle",
    ],
    "adaptive": [
        "logic",
        "code",
        "route",
        "matched",
        "mixed",
        "int8",
        "recipient",
        "transplant",
        "placebo",
    ],
    "routing": "nearest character trigram cosine to practice questions. Per-domain fallback to packed if dev loses more than one correct or cosine margin below 0.03.",
    "extract": "on 10 practice prompts, take activated channels outside core up to 85 percent total",
    "precision": "top 25 percent of packed channels per layer BF16, remaining rows INT8 with independent scales",
    "transplant": "INT8 common core plus BF16 math-only donor suffix, same coordinate family. Compare same-budget random donor.",
    "shards": 3,
    "precision_score": "mean routed squared activation over each practice prompt, maximum of five domain means",
    "paired_drop_pp": 2,
    "test": "No test selection. Decisions require measured noninferiority or retain the packed baseline.",
    "free": "Two new free-response probes per domain. No answer options or answer-key access.",
}


def digest(data):
    return wsp_plan.digest(data)


def generate(*, seed=RULES["seed"]):
    assert len(PLACES) == 115
    used = set()
    result = []
    for s, n, offset in (("practice", 10, 0), ("dev", 20, 5), ("test", 200, 15)):
        for j, g in enumerate(DOMAINS):
            rng = random.Random(seed + offset * 100 + j)
            labels = [i % 4 for i in range(n)]
            rng.shuffle(labels)
            for i in range(n):
                while True:
                    family = "forward"
                    if g == "math":
                        a, b, c = rng.sample(range(11, 100), 3)
                        m = rng.choice([13, 17, 19, 23, 29, 31])
                        if i % 2:
                            a += 100
                            q = f"Compute the remainder when {a} times {b} plus {c} is divided by {m}."
                            value = (a * b + c) % m
                            family = "remainder"
                        else:
                            q = f"Find the value of {a} + {b} - {c}."
                            value = a + b - c
                            family = "addition"
                        gold = str(value)
                        opts = [
                            str(value + x)
                            for x in rng.sample(
                                [
                                    v
                                    for v in range(-6, 7)
                                    if v != 0 and (i % 2 == 0 or 0 <= value + v < m)
                                ],
                                3,
                            )
                        ]
                    elif g == "capital":
                        k = i % 2
                        a, b = PLACES[offset + i // 2]
                        q = (
                            f"Which city is the national capital of {a}?"
                            if not k
                            else f"Which country has {b} as its capital?"
                        )
                        gold = a if k else b
                        family = "reverse" if k else "forward"
                        pool = PLACES[offset : offset + n // 2]
                        opts = rng.sample(
                            [p[1 - k] for p in pool if p[1 - k] != gold], 3
                        )
                    elif g == "sort":
                        values = rng.sample(range(11, 100), 4 + i % 3)
                        if values == sorted(values):
                            continue
                        family = str(len(values))
                        q = (
                            "Sort in ascending order: "
                            + ", ".join(map(str, values))
                            + "."
                        )

                        def render(seq):
                            return ", ".join(map(str, seq))

                        ordered = sorted(values)
                        gold = render(ordered)
                        distract = []
                        for h in range(len(values) - 1):
                            x = ordered.copy()
                            x[h], x[h + 1] = x[h + 1], x[h]
                            distract.append(render(x))
                        opts = rng.sample(distract, 3)
                    elif g == "logic":
                        names = rng.sample(NAMES, 4)
                        rel = [
                            f"{a} is taller than {b}"
                            for a, b in itertools.pairwise(names)
                        ]
                        rng.shuffle(rel)
                        family = [
                            "tallest",
                            "shortest",
                            "second tallest",
                            "second shortest",
                        ][i % 4]
                        q = ". ".join(rel) + f". Who is the {family}?"
                        gold = names[[0, 3, 1, 2][i % 4]]
                        opts = [x for x in names if x != gold]
                    else:
                        a = rng.sample(range(10, 99), 5)
                        idx = rng.randrange(1, 5)
                        family = "index" if not i % 2 else "slice"
                        expr = f"x[-{idx}]" if not i % 2 else f"x[::-1][{idx}]"
                        q = f"In Python, x = {a}. What does print({expr}) output?"
                        gold = str(a[-idx] if not i % 2 else a[::-1][idx])
                        opts = rng.sample([str(x) for x in a if str(x) != gold], 3)
                    if q not in used:
                        break
                used.add(q)
                opts.insert(labels[i], gold)
                result.append(
                    {
                        "id": f"{s}-{g}-{i:03}",
                        "panel": s,
                        "group": g,
                        "family": family,
                        "question": q,
                        "options": opts,
                        "gold": labels[i],
                    }
                )
    return result


def scramble(mask, parent, seed):
    rng = np.random.default_rng(seed)
    if np.any(mask & ~parent):
        raise ValueError("outside parent")
    scores = rng.random(mask.shape, dtype=np.float32)
    scores[~parent] = 2
    rank = np.argsort(np.argsort(scores, axis=-1), axis=-1)
    return rank < mask.sum(-1, keepdims=True)


def masks(folder):
    def get(name):
        data = (folder / (name + ".bits")).read_bytes()
        return cross_masks.unpack(data, protocol.SHAPE)

    p = get("packed")
    d = {g: get(g) for g in DOMAINS[:3]}
    c = d["math"] & d["capital"] & d["sort"]
    if (
        c.sum() != 1496159
        or p.sum() != 2359296
        or any((v & ~p).any() for v in d.values())
    ):
        raise ValueError("different study")
    return {
        "packed": p,
        **d,
        "core": c,
        "no_core": p & ~c,
        "rand_core": scramble(c, p, 701),
        "rand_task": scramble(d["math"], p, 702),
        "blend": get("blend"),
        "shuffle": get("shuffle"),
    }


def freeze(root, prior):
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    data = generate()
    files = {"packed": prior / "cross-domain-4/masks/55-blend.bits"}
    for name, artifact in zip(
        (*DOMAINS[:3], "blend", "shuffle"),
        ("math-85", "capital-85", "sort-85", "blend-98", "shuffle"),
        strict=True,
    ):
        files[name] = prior / "wsp-6b/library" / (artifact + ".bits")
    if (prior / "wsp-masks.zip").exists():
        from experiments.cale import circuit_library, wsp_library

        archive = wsp_library.load(prior)
        base = circuit_library.Library(prior / circuit_library.FILENAME).load(
            "55-blend"
        )
        blobs = {
            k: cross_masks.packed(base if k == "packed" else archive[p.stem])
            for k, p in files.items()
        }
    else:
        blobs = {k: p.read_bytes() for k, p in files.items()}
    spec = {
        "rules": RULES,
        "revision": preflight.REVISION,
        "panel": digest(data),
        "sources": {k: hashlib.sha256(raw).hexdigest() for k, raw in blobs.items()},
    }
    if (root / "plan.json").exists():
        if digest(preflight.read(root / "plan.json")) != digest(spec):
            raise ValueError("plan changed")
        return
    for name, raw in blobs.items():
        (root / (name + ".bits")).write_bytes(raw)
    masks(root)
    full.dump(root / "questions.json", data)
    full.dump(root / "plan.json", spec)
    print("FROZEN", digest(spec), len(data))


def check(root):
    spec = preflight.read(root / "plan.json")
    rows = preflight.read(root / "questions.json")
    if (
        digest(spec["rules"]) != digest(RULES)
        or digest(rows) != spec["panel"]
        or rows != generate()
    ):
        raise ValueError("inputs changed")
    for k, h in spec["sources"].items():
        if hashlib.sha256((root / (k + ".bits")).read_bytes()).hexdigest() != h:
            raise ValueError("source changed")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    freeze(a.root, a.prior)
