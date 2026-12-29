"""Four mean directions at a fixed token alignment, fit before downstream inference."""

from experiments.cale import causal_flow as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "gridfit-91"
SEED = 280140
BATCH = 8
ARMS = ()
weight = prior.weight
project = prior.project
KEYS = ("R1", "R4", "L1", "L4")
HASHES = {
    280140: "dd407755b48312624c6fdb707b74e648a3d5a5e2cfaafde4334d206fd81e3f5e",
    280141: "d7f0f246786b23c23ff8e2f543a601c7c9883c111e2dcd8b55cda79de69f2da3",
    280142: "e35bdab7df5f82cd5c28bf5875758147d3a16a59c2d5aa8df6c61a75a7710ad5",
    280143: "6480bb6443ca7fcdc5c9477d129887911d77734688ff581e96c70a6cbc245054",
    280145: "b19d83736a6bf4d895652f82527ca5d355ba968fedc80d17c959647565456e68",
    280146: "7637bc3e8922773e3ee1b7c0862af0d04eacae2dd2d56ba73802d0b0d1bdbffa",
    280147: "b31e53fe50bc57ed92122cc6f57bf38f0bfbb41ad5aff7c94f68057fe8de32ad",
    280148: "f4f1e4ed6d253e77f6504759532fdd3e3153cd0663e11e552f429d6d8394bbdd",
    280151: "006d80e13d2bbf840fa3b380920476ad03fd0d34d9436c9ff506b0e62cb09de3",
    280152: "df3d7ed4083d1a4de67f5ec97643a444727b324bd9132670539b49e873c7827b",
    280154: "3bc7147a27f5624a78335295f8ca095ff03b30acd3aa12ad04a811f190b956b0",
    280155: "06469ba17e9a8c688e291c40b4f52a03f744cb06c2efc89c9b00931037e84ecc",
    280156: "25541daa0beb4d4f4cd278e9db63921b79025f3c3b68ed9e35fb80b0cb3edca2",
    280157: "ee744c33f986a7de666346a608e417ad1c20d5c92d8c59666cf514d4a9a3b79e",
    280158: "96d3427a5e069601f56415b20d805b96043a02871efe4bb05daa2a1a586d025f",
    280160: "7161a1b8892674f043dae7376e967d4e6eab0308e794deccd8f9f8ef4323faf8",
    280161: "6db53f1969fcad2a404763ba1890f46b3bbc51c0dff42fe7cc5cf28ece903db5",
    280162: "cc6a6a762c2bf810c1b287594233539822638fc96cdec1eff09c29ff2954a72b",
    280163: "02ca7b8b1a8ed094d19a64226495af17a6e201bed67d8d0e2fdc1e4c8dadfb70",
    280164: "7f6d9c68ab2be8ab1bfe1371806e2dcafdde5a7b98b429341f870f0979f34628",
    280165: "f0fe5176551cbeca200abaaf341143ee2f58c929fb2effbdcf2d1329d0c93712",
    280168: "fd325e0ca960871fc28f5c221823e93a29b1ea3b7386883db93596667a1ebea2",
    280169: "875b02cf190cae24a3df24c5e6e4d664e6ccd64bf4a0b95c641a55b206873f94",
}
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "tokens": HASHES[SEED],
    "order": list(KEYS),
    "design": "Qwen4-35B-A3B post layer 19, unchanged native Korean minimal pairs. 48 lists, 2 endpoints x 2 ranks x 2 suffixes x 2 endings. Replicate the frozen input hashes. Use no answer scores or item selection. Save four natural difference sums per shard. Report Gram geometry without interpreting it as behavior.",
    "fit": "Each condition separately: average 부터 minus 에서 over 96 pairs (both endings, all lists). Keep a single flattened 43 x 8192 vector per question type, matched to list and option tokens only. Both raw means and versions rescaled to common root mean squared norm of the four kept. Apply each to all four types on new inputs. Compare physical last minus first, at unchanged suffix, with plus on 에서 and minus on 부터. Do not select a direction by accuracy.",
    "test": "R1 primary anchor from prior experiments. Its action on L1 isolates matching ordinal while L4 isolates matching answer and R4 matches neither. Test those predictions in both scales and both edit signs against matched controls. Report corresponding tests for the other donors and an equal endpoint-bias prediction. Freeze all details before the two response runs.",
}


def fresh(seed):
    return prior.fresh(seed, "axisgrid")


def rows():
    return fresh(SEED)


def contract():
    return prior.screen.design.seal(rows(), RULES)


def label(r):
    return ("L" if r["left"] else "R") + str(r["k"])


def validate_ids(rows, ids, seed):
    check(
        len(rows) == len(ids) == 768 and lab_plan.digest(ids) == HASHES[seed],
        "grid token fingerprint",
    )
    for i, (r, z) in enumerate(zip(rows, ids, strict=True)):
        check(
            label(r) == KEYS[i % 4]
            and r["suffix"] == i // 4 % 2
            and r["block"] == i // 16
            and r["style"] == 2 * (i // 8 % 2)
            and r["form"] == "original",
            "ordering",
        )
        for bit, site in ((1, 28), (2, 25), (4, 26)):
            check(
                [
                    j
                    for j, (a, b) in enumerate(zip(z, ids[i ^ bit], strict=True))
                    if a != b
                ]
                == [site],
                "off-target difference",
            )
