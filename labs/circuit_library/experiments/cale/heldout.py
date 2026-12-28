"""Pre-specified held-out prompts, label orders and free-answer scoring."""

import random
import re

from experiments.cale import geometry, protocol, report

SEED = 20261228
CITIES = (
    ("China", "Beijing"),
    ("India", "New Delhi"),
    ("Russia", "Moscow"),
    ("Egypt", "Cairo"),
    ("Pakistan", "Islamabad"),
    ("Bangladesh", "Dhaka"),
    ("Belgium", "Brussels"),
    ("Denmark", "Copenhagen"),
    ("Ireland", "Dublin"),
    ("Hungary", "Budapest"),
    ("Romania", "Bucharest"),
    ("Croatia", "Zagreb"),
    ("Chile", "Santiago"),
    ("Argentina", "Buenos Aires"),
    ("Mexico", "Mexico City"),
    ("Colombia", "Bogota"),
    ("Uruguay", "Montevideo"),
    ("Ecuador", "Quito"),
    ("Cuba", "Havana"),
    ("Iceland", "Reykjavik"),
)
LABELS = "ABCD"


def jobs():
    """Freeze a primary contrast before the remaining cut levels."""
    yield "baseline", 0, True
    for cut in (geometry.PRIMARY, 50, 55, 60, 70, 75):
        for method in (
            "activation",
            "geometry",
            "random-101",
            "random-202",
            "random-303",
        ):
            yield (
                method,
                cut,
                cut == geometry.PRIMARY or method not in ("random-202", "random-303"),
            )


def tasks():
    rng = random.Random(SEED)
    previous = {row["prompt"].split("?")[0] for row in protocol.items()}
    for group in ("math", "capital"):
        targets = list(range(4)) * 5
        rng.shuffle(targets)
        for i, target in enumerate(targets):
            if group == "math":
                a, b, c = (rng.randrange(11, 100) for _ in range(3))
                m = rng.choice((17, 19, 23, 29, 31))
                question = f"What is the remainder of ({a} * {b} + {c}) divided by {m}?"
                gold = str((a * b + c) % m)
                pool = [str(x) for x in range(m) if str(x) != gold]
                tail = "Put only the integer on the last line."
            else:
                country, gold = CITIES[i]
                question = f"What is the capital of {country}?"
                pool = [city for _, city in CITIES if city != gold]
                tail = "Put only the English city name on the last line."
            if question[:-1] in previous:
                raise ValueError("prompt leakage")
            previous.add(question[:-1])
            options = rng.sample(pool, 3)
            options.insert(target, gold)
            yield {
                "id": f"new-{group}-{i + 1:02}",
                "split": group,
                "gold": gold,
                "prompt": question + " " + tail,
                "options": options,
            }


def choice(row, rotation):
    values = row["options"]
    order = values[rotation:] + values[:rotation]
    question = row["prompt"].split("?")[0] + "?"
    options = "\n".join(
        f"{letter}. {value}" for letter, value in zip(LABELS, order, strict=True)
    )
    return (
        question + "\n" + options + "\nRespond with only the letter A, B, C or D.",
        order.index(row["gold"]),
    )


def standalone(text, row):
    # Accept a whole designated answer line only. Never extract a digit from a calculation.
    text = report.normalize(text)
    for mark in ("**", "$", "\x60", r"\(", r"\)", r"\[", r"\]"):
        text = text.replace(mark, "")
    text = re.sub(r"^(?:(?:final )?(?:answer|result|line)|remainder)\s*:\s*", "", text)
    if row["split"] == "capital":
        country = report.normalize(row["prompt"].split("?")[0].split(" of ")[1])
        text = re.sub(
            r"^the capital (?:city )?of " + re.escape(country) + r" is ", "", text
        )
    else:
        text = re.sub(r"^(?:the )?remainder is ", "", text)
    text = text.strip().removesuffix(".").strip()
    for _ in range(2):
        match = re.fullmatch(r"\\(?:boxed|text)\{([^{}]+|\\text\{[^{}]+\})\}", text)
        if match:
            text = match[1].strip()
    if row["split"] == "math":
        return text if re.fullmatch(r"-?\d+", text) else None
    return text if re.fullmatch(r"[a-z]+(?: [a-z]+){0,2}", text) else None


def grade(answer, row):
    if answer["status"] != "ok" or not answer["answer"].strip():
        return False, False
    lines = [s.strip() for s in answer["answer"].splitlines() if s.strip()]
    gold = report.normalize(row["gold"])
    strict = report.normalize(lines[-1]) == gold
    first, last = standalone(lines[0], row), standalone(lines[-1], row)
    # Avoid credit when a second, conflicting standalone answer is present.
    candidates = {x for x in (first, last) if x is not None}
    return strict, candidates == {gold}
