"""Freeze practice, development and unseen checks for the packed-reader experiment."""

import hashlib
import itertools
import json
import random
import re
import secrets

from experiments.cale import (
    allocation,
    cross_domain,
    full,
    heldout,
    preflight,
    protocol,
)

DOMAINS = ("math", "capital", "sort")
BUDGET = {"observe": 25, "search": 25, "guard": 18, "regression": 14}
COUNTRIES = (
    ("Benin", "Porto-Novo"),
    ("Gambia", "Banjul"),
    ("Iceland", "Reykjavik"),
    ("Eritrea", "Asmara"),
    ("Gabon", "Libreville"),
    ("Mauritania", "Nouakchott"),
    ("Senegal", "Dakar"),
    ("Liberia", "Monrovia"),
    ("Bosnia and Herzegovina", "Sarajevo"),
    ("Belize", "Belmopan"),
    ("Mauritius", "Port Louis"),
    ("Uzbekistan", "Tashkent"),
    ("Tajikistan", "Dushanbe"),
    ("Turkmenistan", "Ashgabat"),
    ("Pakistan", "Islamabad"),
    ("Kyrgyzstan", "Bishkek"),
    ("Bangladesh", "Dhaka"),
    ("Suriname", "Paramaribo"),
    ("Botswana", "Gaborone"),
    ("Guyana", "Georgetown"),
    ("Malawi", "Lilongwe"),
    ("Namibia", "Windhoek"),
    ("Luxembourg", "Luxembourg"),
    ("Armenia", "Yerevan"),
    ("Maldives", "Male"),
    ("Brunei", "Bandar Seri Begawan"),
    ("Moldova", "Chisinau"),
    ("Poland", "Warsaw"),
    ("Togo", "Lome"),
    ("Chad", "N'Djamena"),
)
HYPOTHESIS = "A small projection on routed output rows may shorten verbose answers without losing correct content. Compare decoding, normalization and matched random changes."
RULES = {
    "domains": DOMAINS,
    "protocol": "paired-prefix-v2",
    "hypothesis": HYPOTHESIS,
    "budget": BUDGET,
    "edits": [0.5, 1.5],
    "layers": 2,
    "rows": 32,
    "seed": 62871,
    "specialist_keep": [0.85, 0.95],
    "blend_keep": [0.95, 0.98],
    "max_new": 512,
    "packed": "55-blend",
    "new_guard_per_domain": 6,
    "targets": {"content": 40, "strict": 39, "tokens": 5500, "seconds": 60},
    "promotion": "No per-item content losses, no additional truncation. Break ties by raw strict, then tokens. Guard can veto only.",
}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def questions(seed):
    rng = random.Random(seed)
    used = {
        q["prompt"].split("?")[0]
        for q in itertools.chain(
            protocol.items(),
            heldout.tasks(),
            allocation.tasks(),
            cross_domain.questions(),
        )
    }
    pool = [
        p
        for p in COUNTRIES
        if f"What is the capital of {p[0]}" not in used
        and p[0] not in ("Benin", "Gambia", "Chad", "Maldives", "Togo")
    ]
    rng.shuffle(pool)
    out = {}
    for panel, n in (
        ("practice", 5),
        ("dev", 4),
        ("guard", RULES["new_guard_per_domain"]),
    ):
        items = []
        for group in DOMAINS:
            for i in range(n):
                while True:
                    if group == "math":
                        a, b, c = rng.sample(range(11, 100), 3)
                        m = rng.choice((17, 19, 23, 29, 31))
                        q = f"What is the remainder of ({a} * {b} + {c}) divided by {m}"
                        suffix = "Put only the integer on the last line."
                        gold = str((a * b + c) % m)
                    elif group == "capital":
                        country, gold = pool.pop()
                        q = f"What is the capital of {country}"
                        suffix = "Put only the English city name on the last line."
                    else:
                        values = rng.sample(range(11, 100), 4)
                        if values == sorted(values):
                            continue
                        q = "Sort these integers in ascending order: " + ", ".join(
                            map(str, values)
                        )
                        suffix = (
                            "Put only the comma-separated numbers on the last line."
                        )
                        gold = ", ".join(map(str, sorted(values)))
                    if q not in used:
                        break
                used.add(q)
                items.append(
                    {
                        "id": f"{panel}-{group}-{i + 1:02}",
                        "split": group,
                        "prompt": q + "? " + suffix,
                        "gold": gold,
                    }
                )
        out[panel] = items
    return out


def freeze(path, packed):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (path / "plan.json").exists():
        raise FileExistsError("study already frozen")
    panels = questions(secrets.randbits(64))
    meta = preflight.read(packed / "packed.json")
    if meta["revision"] != preflight.REVISION or meta["mask"] != RULES["packed"]:
        raise ValueError("unexpected checkpoint")
    for panel, rows in panels.items():
        full.dump(path / f"{panel}.json", rows)
    plan = {
        "rules": RULES,
        "snapshot": digest(meta),
        "data": {k: digest(v) for k, v in panels.items()},
    }
    full.dump(path / "plan.json", plan)
    return digest(plan)


def grade(record, task):
    if record["status"] != "ok" or not record["answer"].strip():
        return False, False
    if task["split"] != "sort":
        return heldout.grade(record, task)
    lines = record["answer"].strip().splitlines()
    good = set()
    for line in (lines[0], lines[-1]):
        x = line.strip().strip("[]*" + chr(96) + " .")
        if re.fullmatch(r"\d+(?:\s*,\s*\d+){3}", x):
            good.add(", ".join(a.strip() for a in x.split(",")))
    return lines[-1].strip() == task["gold"], good == {task["gold"]}


def normalize(record, group):
    if group != "math":
        return record
    answer = re.sub(r"(?m)^\*\*(\d+)\*\*\Z", r"\1", record["answer"].rstrip())
    return {**record, "answer": answer}


def score(records, tasks, formatted=False):
    if len(records) != len(tasks) or len({x["id"] for x in tasks}) != len(tasks):
        raise ValueError("incomplete or duplicate responses")
    rows = []
    for r, q in zip(records, tasks, strict=True):
        if (
            r["id"] != q["id"]
            or r["status"] not in ("limit", "ok", "empty")
            or not 0 <= r["tokens"] <= 512
        ):
            raise ValueError("invalid generation record")
        strict, content = grade(normalize(r, q["split"]) if formatted else r, q)
        rows.append(
            {
                "item": r["id"],
                "group": q["split"],
                "n_tokens": r["tokens"],
                "strict": bool(strict),
                "content": bool(content),
                "cut": r["status"] == "limit",
            }
        )
    return rows


def totals(rows):
    return {
        k: sum(x[k] for x in rows) for k in ("content", "strict", "cut", "n_tokens")
    } | {"n": len(rows)}


def passed(base, cand, subject=None):
    if not base or [x["item"] for x in base] != [x["item"] for x in cand]:
        raise ValueError("cannot compare unpaired runs")
    pairs = [
        (b, c)
        for b, c in zip(base, cand, strict=True)
        if subject is None or b["group"] == subject
    ]
    return bool(pairs) and all(
        (not b["content"] or c["content"]) and (b["cut"] or not c["cut"])
        for b, c in pairs
    )


def rank(rows):
    s = totals(rows)
    return (-s["content"], s["cut"], -s["strict"], s["n_tokens"])


def panel(path, name):
    plan = preflight.read(path / "plan.json")
    data = preflight.read(path / f"{name}.json")
    if digest(data) != plan["data"][name] or digest(plan["rules"]) != digest(RULES):
        raise ValueError("changed experiment")
    return data
