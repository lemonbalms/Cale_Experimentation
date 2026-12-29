"""Paired Korean wordings with two option orders and fixed readout subspaces."""

import hashlib
from collections import Counter
from pathlib import Path

from experiments.cale import causal_normswap as prev
from experiments.cale import preflight
from experiments.cale.causal_stats import check

prompts = prev.prompts
SEEDS = (280199, 280200)
NAME = "glyph-135"
SEED = SEEDS[0]
FRAMES = prev.FRAMES
BATCH = prev.BATCH
ROT = prev.ROT
FIRST = prev.FIRST
MIDDLE = prev.MIDDLE
ANCHOR = prev.prior.ARMS[:18]
SPLITS = ("carry", "code", "rest", "other", "cross")
ORIGIN = {
    prefix + term + suffix: start
    for prefix, start in (("", "base"), ("r", "via"))
    for term in SPLITS
    for suffix in ("", "_rot1", "_rot2")
}
ORIGIN.update(join="base", rjoin="via")
ARMS = ANCHOR + tuple(ORIGIN)
EDITS = ("all", "via", "last", "cut") + tuple(a + t for a in ("", "r") for t in SPLITS)
IDENTITY = (
    ("noop", "base"),
    ("replay", "base"),
    ("rebuild", "base"),
    ("reset", "base"),
    ("open", "via"),
    ("join", "carry"),
    ("rjoin", "rcarry"),
)


def generate(seed):
    rows = []
    for i, r in enumerate(prompts.make(seed, FRAMES)):
        if i % 2:
            continue
        for layout in (0, 1):
            for suffix, particle in enumerate(prompts.PARTICLES):
                v = r["options"]
                o = v[-layout:] + v[:-layout]
                g = o.index(r["list"][-1])
                key = f"glyph-{seed}-{r['block']}-{r['frame']}-{r['ending']}-{layout}-{suffix}"
                q = r["question"].replace("오른쪽에서", "오른쪽" + particle)
                check(q != r["question"] or not suffix, "wording")
                rows.append(
                    r
                    | {
                        "id": key,
                        "layout": layout,
                        "suffix": suffix,
                        "options": o,
                        "question": q,
                        "gold": g,
                        "slot": g,
                        "letter": "ABCD"[g],
                        "mirror": o.index(r["list"][0]),
                        "candidate": [n in (r["list"][0], r["list"][-1]) for n in o],
                    }
                )
    check(len(rows) == 768, "row count")
    for k in (0, 1):
        for panel in (0, 1):
            c = Counter(
                (r["mirror"], r["gold"])
                for r in rows
                if r["layout"] == k and r["panel"] == panel
            )
            check(len(c) == 12 and set(c.values()) == {16}, "layout balance")
    return rows


def rows():
    return generate(SEED)


def weights(source, packed, tok):
    import torch
    from safetensors import safe_open

    letters = [tok.encode(c, add_special_tokens=False) for c in "ABCDEFGH"]
    check(all(len(v) == 1 for v in letters), "single tokens")
    ids = [v[0] for v in letters]
    check(len(set(ids)) == 8, "distinct")

    def select(path):
        with safe_open(path, framework="pt", device="cpu") as f:
            if "lm_head.weight" not in set(f.keys()):
                return None
            w = f.get_slice("lm_head.weight")
            return torch.stack([w[j : j + 1][0] for j in ids])

    src = Path(source)
    idx = preflight.read(src / "model.safetensors.index.json")["weight_map"]
    h = select(src / idx["lm_head.weight"])
    packed = Path(packed)
    matches = [
        a
        for key in preflight.read(packed / "packed.json")["common"]
        if (a := select(packed / key)) is not None
    ]
    check(
        len(matches) == 1
        and h.dtype == torch.bfloat16
        and h.shape == (8, 2048)
        and torch.equal(h, matches[0]),
        "readout",
    )
    singular = []
    for a in h.double().chunk(2):
        s = torch.linalg.svdvals(a - a.mean(0))
        check(s[2] > 1e-6 and s[3] < 1e-10, "rank")
        singular.append([round(v, 8) for v in s.tolist()])
    return h, {
        "ids": ids,
        "sha": hashlib.sha256(h.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "singular": singular,
    }


def fingerprint(source, packed):
    tok = preflight.check_tokenizer(Path(packed))
    _, head = weights(source, packed, tok)
    print(head)
    for seed in SEEDS:
        print(seed, prompts.fingerprint(generate(seed), tok))


HEAD = {
    "ids": list(range(32, 40)),
    "sha": "94514bcae7c36fc5ce1772f6207c1ee19346d7ec7d7de9e44a826040b3ee8a47",
    "singular": [
        [0.70695377, 0.66142641, 0.64953461, 0.0],
        [0.71863745, 0.69710881, 0.67892062, 0.0],
    ],
}
FINGERPRINTS = {
    280199: (
        "ab82b8d4ddd6ff9a38f2623772c590b0218f5e40dc5c06f2fd942ca17c0d6295",
        "50170a74bf5d1581bda412d851575b2af0e40e3cf57963278d92623cf177557a",
    ),
    280200: (
        "c058bdcc5e6d46e560876ad69368342b9ea67a944670e87133b7587f9c515d2f",
        "323ab120f7d4cb49cbf8c9aaa4245b74919154fbad2921cc20544288e9867187",
    ),
}
SITES = "d65bbe27788986d3885ab959ea8d11f7397c6bbed32313235d0eb9376599bc3a"
TESTS = (
    "native",
    *EDITS,
    *(
        a + k
        for a in ("", "r")
        for k in ("code_other", "code_rest", "rest_code", "donor", "number", "letter")
    ),
)
MULTIPLICITY = len(TESTS) * 2 * 2
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "head": HEAD,
    "frames": list(FRAMES),
    "batch": BATCH,
    "arms": list(ARMS),
    "tests": list(TESTS),
    "multiplicity": MULTIPLICITY,
    "restore": list(map(list, IDENTITY)),
    "design": "Two fixed cohorts 280199 and 280200. Each list has both wordings, endings and particles, original options and all numbers cyclically shifted right one option. A-D printed labels unchanged. No exclusion. Compare both layouts on the same lists. All scores in canonical A-D order.",
    "site": "Reproduce L19 list+options, L21 V and L38 last and cut. In both base and V at L39 last token change only carried R before adding unchanged realized A. Carry swaps R. SVD in float64 of centered output rows A-D (code) or E-H (other), rank 3 threshold 1e-6 with fourth <1e-10. Project R difference separately in each of four streams. Rest is the orthogonal remainder. Cross adds other layout's R difference to recipient R. Round modified R to BF16 once then add A in BF16. Require raw relative reassembly and orthogonality errors <1e-9 and exact BF16 joined state, prefix and output replay. Record actual post-addition norms and direction error including zeros. Never edit logits.",
    "controls": "Two within-token signed permutations, matching each realized change to rel 1e-9. For each comparison require raw and after subtracting each absolute paired control change (for differences subtract absolute difference of controls). E-H is a same-rank control, not norm matched. Identity and recomposition controls exact on all answers.",
    "metric": "Last minus first option logit and analogous winner contrast, other and ties zero. Native 부터 minus 에서. Sign + for 에서, - for 부터 on edited minus start, negate on cut and r-prefixed reverse interventions. Origin is base or via. code_other/code_rest/rest_code compare signed effects. cross uses receiving layout. donor scores cross using donor layout. letter=donor-cross, number=cross-donor. This identifies letter or physical option vs list-relative selection, not value vs position or letter vs printed slot.",
    "decision": "Each frame and metric separate. Require all ending/layout/particle cells (native pairs both particles) positive in both panels and lower percentile limit >0 with paired list bootstrap 100000 draws, stratified 24+24 RNG 291953, equal tails .025/multiplicity. Conjunction over cells. Require both cohorts, directions and metrics including native for a local conclusion. Code attribution also requires carry and code_other. To prefer code or remainder require appropriate direct contrast. For cross require donor and letter or cross and number together. A score effect alone is not a changed answer. For a path require all, via, last, cut, carry and candidate pass and same list per panel with opposite distinct native answers exchanged on forward and restored on reverse, both controls unchanged in all 8 cells. Require all on that list separately for full-chain attribution. Show strict intersections and individual answer counts separately. No inference across other tasks.",
}


def contract_for(data, rules):
    from experiments.cale import lab_plan

    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "changed order")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)


PAIRS = (
    ("code_other", "code", "other"),
    ("code_rest", "code", "rest"),
    ("rest_code", "rest", "code"),
    ("letter", "donor", "cross"),
    ("number", "cross", "donor"),
)
LOCAL = {
    "carry": ["carry"],
    "code": ["code", "code_other"],
    "rest": ["rest"],
    "code_over_rest": ["code", "code_other", "code_rest"],
    "rest_over_code": ["rest", "rest_code"],
    "letter": ["donor", "letter"],
    "number": ["cross", "number"],
}
PATHS = ("carry", "code", "rest")
