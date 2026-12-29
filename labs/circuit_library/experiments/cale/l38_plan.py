"""Shared readout, frozen stimulus hashes and independent test panels for L38."""

from experiments.cale import injection_plan as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

SITES = prior.SITES
generate = prior.generate
CONDS = prior.CONDS
DONORS = {"suffix": 1, "display": 2, "same": 3}
FP = {
    280210: (
        "bc97dda6c843e2c42ea2edb8d5399fce14cdd92cd86985b7db940219d0f4e842",
        "d15145ee86b14bdd7606889531f9b5303e646498623be19228070bf90b195274",
    ),
    280211: (
        "edb07c6cd4ed9dcfe2fd8a1cf8614172b4de2a70a4c846ceba50ffabfa091ad3",
        "09770f8895d1f70fb6b1e4c9d5ebd50cf81c5b0b2ff2c7a4058c6d40f5a9eb08",
    ),
    280212: (
        "73643d0615baa1b153a7c535343862d77b77a85c068e2774a05cd25be52fa8df",
        "bb08059101f17969d4a8fd18d4f3b470a12dd1114e529169821363d28f38f0b1",
    ),
    280213: (
        "211e41e639d4fd1051964fe5f06b8e0fa9cee84f0200a0bd65be5d430d0d6b36",
        "7004648c09466f70cc5ed1e08505f8edc2813e593f5982cdce88a6227a4ddb88",
    ),
    280214: (
        "44f3447c0fd5d3a22f059f7e8e85ecf5ac51ba7078be9bdbd5066ed6ee4637ef",
        "441127e88dfeff3f22fe50a403529716211d12225fd810b675dcdeb565e7ca45",
    ),
    280215: (
        "38dbfa958a1d4c61eb6aea9a194af9fd3e5cfc428330e8072a7258680dedc959",
        "1d40c806641789e2677e7580428b40996d4cc38bb315576323c6bb355abcac1e",
    ),
    280219: (
        "e9debf8cfbd79550f90418fa6e04adfe0146006b87f0991e2c275a370affe861",
        "50f6e46c795727bb92b1494e044042e58d4f619b559e3465d2ea864522d12b5a",
    ),
    280221: (
        "5f82a955f7163ac72dcb6c8d38291b99951b09931cc0a51e55992f96dc36f5c9",
        "cf8062e9ff59ce741520e6b8f9f0a2966f040fcb7b15ec1e26c5ae55d41fe950",
    ),
    280222: (
        "6b670d4769b9806300a8897843595886f3841851454a72209e95bf3a26c5747d",
        "1ca9f57942411bdbf6a0ce9f0649374195d9b276b89a5db0a0f15bf9b49abf38",
    ),
    280223: (
        "4e170da833efe0a4a58509b2a4092d524927890daac02918dc294caa376316c5",
        "fcb2dd0bbb40e9b9204f73fe7f5d1c5951f3a8a8b72805cdfec2cdac49a78d16",
    ),
    280226: (
        "9f39f5540e94ac71a3f8742ee53e71ed2b8d3ec114512d3088a73d648c403b43",
        "a60eadef05c7c7524ee171e0021ce296acb8f0ab5212423b0d2061d813d34c46",
    ),
    280227: (
        "6502021120b72f1dc54b8a31839edc732688e5671704f9d9eb6b98a0a231d2a3",
        "6af2d5b0ae91ba5120a5a1e0459754adb24f19ad2ac28a12e030f664a109c9f2",
    ),
    280228: (
        "19453e2a1bbe34758399f3b40538dcd5d5b87197fe1d1dd4185109977e494f2b",
        "786b4719fad17a77fe6e4cdd9e6b4103b020f5568a71c846a8845bbc8a2d58c4",
    ),
    280230: (
        "3fcc00c559c3a80835bc71106859526ae1ea4ca7d7da4de869fbd159b95b5ed6",
        "0a492405f5af2c8c73ddf2ed1ef1dbc817d311fb5db5775f10f3f97b4ad92e25",
    ),
    280231: (
        "4b4a7bb98158b4cc619a886b08ca29be7ff7ae14ada30322384714d618d52b22",
        "b5ba9c22c2e472984076400752781c252ed632ead530c7155e9cbf5b7fb88dff",
    ),
    280232: (
        "5d1f7cf7c1b7f55794f7679bc6f5fae378cdb0fd09c7aba9424322d34f8b6956",
        "db18a08508b434fd265707cabb0023e8425d0b00bd9946846b30ba41b5c95128",
    ),
    280233: (
        "7e4d4c20c77724690c8a39a9213e61d61af7eaf27821c6d44e542d181219a632",
        "3a8588236114e48ab483ce2891ab0bbbf600a44adf0df4b0379c14b9d4c2b014",
    ),
    280234: (
        "7a504150200663ea2e6bd519fbeb8362593bbf53f15d8762e8f3c09a9eac5174",
        "51cedaf796add32e4a98bb29baf03a4387700c8e58fcab8d559073d7b6cafbe7",
    ),
    280235: (
        "9d186608608104128f0937bb41f6f3f8906af3425bf76d583685374467c14e27",
        "0b96a272f6ec4e16c18984fa1427520667ee2be0369eee5cf927988e0f1ba4f3",
    ),
    280236: (
        "9b66e8433a9d7f9be77f9c7db3648685f2ebc6a6d9595bc6423bd04933443920",
        "34bce5c1fc1413c24dfa849fa918587a55a6c168effb41006d0d57c815538c95",
    ),
    280238: (
        "c699212c2b01edf96dc13d69e6a276f8cd380f352961bde7a114cd70faf367c3",
        "a384779726b21f60bfb08a436cc2b0f1eeb88f792bfc2bf731f66c36de586d3b",
    ),
    280239: (
        "5b28fd333b87ba8de478eac3d1fad231e3e18eac43c3ce6c26a60ff25675a2b8",
        "c85c51d742cc4cb908fe8fda7e6470e577cf4702afe803c2a4ff6747dd2f37b7",
    ),
    280242: (
        "911a60b2b88cafbdae329efb099d279529d7e6f2c8ce094cde9a290eb17c12ec",
        "3d5470b7b3c874296f8b5d76013ab61af8f638f6b21d0870e320e5d80d7cf439",
    ),
    280246: (
        "b0c874ff4915ee4221e3fe2c5423f26152e8245aa743aa1eb8fbfacf41973949",
        "93cfecd9c6503f9cd745e8d12940a413ce8a1babfc35eeffe80c83cadc463081",
    ),
    280247: (
        "1f35e531ef644bb67d16447f8e481a7f51f9db07b37a2cf87d2b1b55a3738cf3",
        "53bc8f3e84d0f20549fadb0dee71c2727edc6aba46c3265bc6d3111c89f97932",
    ),
    280248: (
        "6e65c04dba73100c8f6cb8bfb211710fd1f8ef149fec2ffd26cecdcad8cc9759",
        "467797eead36e709186b5c64820afd4755c5c7a03f23ac2d09047be621daf364",
    ),
    280254: (
        "c8420b73cf0840494247d609aadd0d9ec4e0d06dd95cb8b4ba8aff25636ae2a6",
        "cc0be928f8b5bf3c2a22978f4d1ae2db75bbfe1250c78c5933b2a9e3b36f1775",
    ),
    280255: (
        "e47f76e91c4bd9c45a550feea06725a4e8567e4e8430098f18e756ae929ca9f2",
        "efb7f97d51dcac2c99904e85da3084d88e34e52516208a8472a64de0eff32738",
    ),
    280257: (
        "149448ef89049b1df9c77d7a64f09be6078fecf4852a7ffbc6e54a590eaa0397",
        "09fd90545f462386d466068117fdd5120b0b1a4a865ca9a0411264cd240c6dbf",
    ),
    280258: (
        "e09fa43b0c9da4bc6913d503c7cb6106d111181aa1f86111f96103fb29caa588",
        "d8e073237d710989f22a4f5d879c3674a743507c507041cd620920011eaf68d7",
    ),
    280262: (
        "80d5702d0e5bf36aa8d1b75db32cc4a51fbb5a82b391321c7ccdbf72dbd202c5",
        "2aa929cd9d13c4057af8c5cfbad92d2540732e30cae2af3da7148e631f8ea04f",
    ),
    280263: (
        "08b340831dd3792c7bf09237a98556f36b00361e4d4ec922fc7a00daec117e32",
        "4747aa200b5140eeb20707f30bc09c97533f04f9c69a28a966d4a654062b3b5d",
    ),
    280266: (
        "58e201c09faa3159f44dddb83c7661b025bc3e1a311b4e6ef275390bc98f4d32",
        "d1038682e7aca8f6e44e9d7d8da726c7743dabc63f366da0ddbe443a46780cc3",
    ),
    280267: (
        "d09739fbaf8e25f14fb167e9c33ca4c4893caa95f0584f44b3918f0103ede00a",
        "e765901b50ac197830739d324980de92e138285b76f3bac005146b6e3f6e6b04",
    ),
    280268: (
        "523c735e2e6858bd3a61de100a4dc820f59c839b5b3b82f198221c2c9edbd6f1",
        "bbd4e6d7139719ca1689921bd2b059b00c058152eb955623c60f2bd2e85709aa",
    ),
    280270: (
        "c083bca8fc38e62663417a05bcdc4fcf14c684ef9fe0a2fdb0bf2ade8b7cbf88",
        "8c30492dc46a54f4ad711146df549fd7c89b7349974c6eb9461f754cc27ac144",
    ),
    280271: (
        "7f008b8d598e053aa70bdb9e0aabd1e35c0ecfb16886a3aa771a37dbecb5c210",
        "f5e514b4cce5cd353a7d61a77fcbd230c7323c3388c233a13a09485dda9aeff7",
    ),
    280272: (
        "fe37b2da2036a42b379250d43ac62f841a2ec35a0d648d18b199ca967d05b9da",
        "8660e45b0ec7ce0426d4f59721fd7c811c4db4d088b249fabd5fee2dd577cc84",
    ),
    280275: (
        "665eff0b9f2989300bca17b3520ea94e7ff34f8d267d7ff201a5436d4ddfff30",
        "6c07323fba4235cac2f1d4f4e8c2e7cb87957d770c51858149c36690c0cd60d2",
    ),
}
BASE = {
    "revision": preflight.REVISION,
    "inputs": prior.RULES["inputs"],
    "eligibility": prior.RULES["eligibility"],
    "donors": DONORS,
    "batch": 8,
    "seeds_controls": prior.RULES["control_seeds"],
    "site": "L38 last prompt token, BF16 R is L37 output, A is gated linear attention update and X=R+A. Run MLP and entire L39. Do not patch scores. Preserve natural prefix. Replay and restore each donor's origin exactly, require bitwise reference logits from independent native process. No subset selection.",
    "test": "Tracked endpoint minus rival logit and unique choice contrast (+1,-1,0 incl ties) before minus after. Raw effect, and effect less absolute paired change under each of two fixed signed permutations of realized X change (relative norm error <=1e-9). Difference of effects subtracts absolute paired null difference. Require all 8 cells by ending, layout and particle in both 24-list panels and lower limit >0, separately in both new cohorts. Stratified paired list bootstrap 100000 PCG64 291953, equal tails .025/512 for each metric and contrast. All conditions conjunctive. Native eligibility mandatory. Preserve original expected choices >=90% within every cell on same. Ties never hits. Opposite answer controls for both flip donors. Record errors and actual truth separately.",
}


def contract(m, seed):
    rows = generate(seed)
    txt, tokens = FP[seed]
    check(
        lab_plan.digest([prior.prev.g.prompts.render(r) for r in rows]) == txt,
        "prompt mismatch",
    )
    return (
        BASE
        | m.RULES
        | {
            "seed": seed,
            "cohorts": list(m.SEEDS),
            "rows": lab_plan.digest(rows),
            "prompts": txt,
            "input_ids": getattr(m, "TOKEN_HASHES", {}).get(seed, tokens),
            "sites": getattr(m, "SITE_HASH", SITES),
            "edits": list(m.TERMS),
            "contrasts": dict(m.PAIRS),
            "restore": dict(m.RESTORE),
        }
    )


def verify(m, folder):
    rules = preflight.read(folder / "rules.json")
    seed = rules["seed"]
    check(
        folder.name == m.SEEDS[seed]
        and rules == contract(m, seed)
        and lab_plan.digest(rules) == m.SIGNED[seed],
        "conditions",
    )
    return seed


def history(m):
    from experiments.cale.region_audit import include

    seen = prior.history()
    for seed in FP:
        include(seen, generate(seed))
        if seed == max(m.SEEDS):
            return len(seen)
    raise ValueError("missing seed")


def groups(m):
    return getattr(m, "SWAPS", DONORS)


def names(m):
    return (
        "base",
        "replay",
        *(d + "_" + k + s for d in groups(m) for k in m.TERMS for s in CONDS),
        *(d + "_" + k for d in groups(m) for k in m.RESTORE),
    )
