"""239. Reused prompts only. Decompose the joint transfer by KV groups and receivers."""

import json
from itertools import product

import numpy as np

from experiments.cale import lab_plan, limb_report, preflight
from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check

PANELS = {280457: "trio-239a", 280460: "trio-239b"}
POST = tuple(range(56, 94))
ZONES = {
    "first": (56, 60),
    "second": (60, 67),
    "third_fourth": (67, 80),
    "instruction": (80, 87),
    "chat": (87, 94),
}
FINE = {
    "label2": (60, 63),
    "space2": (63, 64),
    "number2": (64, 66),
    "answer": (93, 94),
    "think": (92, 94),
    "header": (89, 92),
}
REGIONS = {k: tuple(range(lo, hi)) for k, (lo, hi) in (ZONES | FINE).items()}
check(tuple(t for k in ZONES for t in REGIONS[k]) == POST, "suffix partition")
GROUPS = tuple("".join(x) for x in product("0abh", repeat=3))
PATHS = {k: tuple(k) for k in GROUPS}
PATHS.update({k: (k,) * 3 for k in ("v", "va", "vb", "undo", "all", "none")})
for name in (*REGIONS, *(f"head{j}" for j in range(16))):
    for direction in ("only", "except"):
        key = direction + "." + name
        PATHS[key] = (key,) * 3
KEYS = tuple(f"{m}.{k}" for m in p.MODES for k in PATHS)
RULES = {
    "prior": lab_plan.digest(p.RULES),
    "panels": PANELS,
    "paths": PATHS,
    "regions": REGIONS,
    "gate": "Run only if the joint route verdict holds in both 237 and 238. Reuse first 24 lists per cohort, first slot. Exploratory. No fresh evidence or individual-head confirmation.",
    "groups": "0 unchanged, a KV group 0, b KV group 1, h both, in layer order 27,31,35. Full 64 combinations in each direction. v is both V groups only, va/vb one V group across all layers. At every unedited prefix check that patching a raw 256-coordinate KV group or V group reproduces exactly the corresponding eight query channels at the output projection input, against full exchange and unmodified reference.",
    "destination": "Apply the same mask at all three layers to o_proj inputs from changing U only, matching every other incoming position within that history. Keep all changes at later positions after each step. Compare all, none, single region/head, and complement. First 5 regions partition positions 56..93. Other regions overlap. Indices are zero-based. Head j is the same output channel group index at three different layers. Not a single physical head.",
    "checks": "Match both original backgrounds, undo, all eight joint corners and V-only triple on all four scores, including all and none destination replays. Return U to the receiving background at each step.",
}


def reference(root, s, j):
    key = f"{p.SEEDS[s]}/edit-{j}.json"
    raw = preflight.read(root / key)
    report = preflight.read(p.ROOT / "trio-report.json")
    check(
        report["verdict"]["route"] and report["rules"] == RULES["prior"], "joint gate"
    )
    check(
        lab_plan.digest(raw) == report["hashes"][key]
        and raw["seed"] == s
        and raw["job"] == j
        and raw["blocks"] == list(range(j, 48, 3)),
        "source link",
    )
    return raw


def corner(path):
    selected = tuple(i for i, k in zip(p.TARGET, path, strict=True) if k == "h")
    return next(k for k, v in p.CUBE.items() if v == selected)


def replay(z, src):
    a = np.asarray(list(z.values()))
    check(
        set(z) == set(KEYS) and a.shape == (len(KEYS), 4) and np.isfinite(a).all(),
        "scan arms",
    )
    for m, base in (("pass", "l"), ("cut", "u1")):
        lookup = {k: base for k in ("000", "undo", "none")}
        lookup.update({"all": m + ".triple", "v": m + ".proj.vvv"})
        for k in GROUPS:
            if "h" in k and not set(k) - {"0", "h"}:
                lookup[k] = m + "." + corner(k)
        for k, expected in lookup.items():
            check(z[m + "." + k] == src[expected], "corner replay " + m + "." + k)


def inspect(root, s):
    rows = [None] * 24
    hashes = {}
    for j in range(3):
        source = reference(root, s, j)
        path = f"{PANELS[s]}/scan-{j}.json"
        rec = preflight.read(root / path)
        hashes[path] = lab_plan.digest(rec)
        ids = list(range(j, 24, 3))
        check(
            rec["source"] == lab_plan.digest(source)
            and rec["blocks"] == ids
            and rec["seed"] == s
            and rec["job"] == j
            and rec["rules"] == lab_plan.digest(RULES),
            "scan link",
        )
        for k, z in zip(ids, rec["scores"], strict=True):
            replay(z, source["results"][source["blocks"].index(k)]["scores"])
            rows[k] = z
    return rows, hashes


def main(root):
    groups = {}
    hashes = {}
    for s, label in PANELS.items():
        rows, more = inspect(root, s)
        hashes.update(more)
        y = np.array([r["prompt_gold"] for r in p.generate(s)]).reshape(48, 4)[:24]
        z = {k: np.array([r[k] for r in rows]) for k in KEYS}
        groups[label] = limb_report.describe(z, y)
    return {"groups": groups, "rules": lab_plan.digest(RULES), "hashes": hashes}


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
