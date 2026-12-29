"""Does the trained lag-one V filter actually carry the three-direction choice effect?"""

from experiments.cale import tap_select as selection

SEEDS = {280270: "lagweight-186", 280271: "lagweight-187"}
MAP = "ad62a64ba97c59794c7b9ab86a088b667e88fb66ca7aa6a39296a62d7564845d"
FAMILIES = ("remove", "add", "lag", "stationary", "local", "global")
GROUPS = {
    str(n) + "_" + arm: (n, arm) for n in selection.SIZES for arm in selection.ARMS
}
HEAD = {
    "remove": "send",
    "add": "r",
    "lag": "send",
    "stationary": "r",
    "local": "base",
    "global": "base",
}
STEPS = {f + "_" + g: f for g in GROUPS for f in FAMILIES}
TERMS = ("r", "send", "both", *STEPS)
ANCHORS = {k: HEAD[f] for k, f in STEPS.items() if HEAD[f] != "base"}
CUTS = tuple(k for k, f in STEPS.items() if f in ("remove", "lag"))
PAIRS = {
    f + "_" + str(n) + "_over_" + arm: [
        f + "_" + str(n) + "_target",
        f + "_" + str(n) + "_" + arm,
    ]
    for f in FAMILIES
    for n in selection.SIZES
    for arm in selection.ARMS[1:]
}
RESTORE = {
    "reset_" + g: y
    for g, y in [
        ("origin", "base"),
        ("r", "r"),
        ("transmission", "send"),
        ("three", "both"),
    ]
}
RULES = {
    "map": MAP,
    "basis": selection.BASIS,
    "weight": selection.KEY,
    "intervention": "Receiver R changes by the projection on the frozen discovery-183 R space. At constant projected R contrast the unaltered V (r) with post-convolution V at -3 after changing assistant at -4 (send); both uses only the V projection. Original attention input and all other locations frozen except global ablation. No input filtering.",
    "masks": "Delete 32 or 128 individual V kernel coefficients at offset 4096, column 2 of 4, selected in descending frozen V-subspace leverage with two disjoint controls of identical absolute BF16 value for each coefficient. PCG64 291961. Restore explicitly from separate sparse map. Require exact equality of complete filters and their native and changed V, all attention writes, final reset outputs and scores. Check selected lag-one deletion removes all differences between changed and original inputs in those channels, with no effect elsewhere at -3.",
    "families": "local and global use untouched R without assistant swap; delete weights at -3 only or at all positions in layer 38's attention branch. Lag uses projected R and swapped V evaluated with deleted weights, stationary uses projected R with unswapped V evaluated with same deleted weights. Remove splices the unchanged native channel back into that lag arm; add transfers only those channels to r. Each arm always sets actual V before the delta rule, then full experts and L39. Weight deletion, isolated difference and unperturbed natural output have separate verdicts.",
    "decision": "Both native cohorts eligible. Both single donors, metrics and all paired controls as common test. Path sufficiency and partial necessity require send and add and remove effects and direct superiority to each absolute-matched mask, plus same retention for r, send, add and remove. Literal local transmission attenuation requires positive difference of send versus r less lag versus stationary, and superiority over both physical controls, with each X-null difference subtracted in absolute value; apply same paired list tests per metric and require same retention for lag and stationary. Natural local and global weakening require respective raw versus native effects and superiority over both matched controls, reported separately without a retention gate (no donor). All primary at 128, 32 separate planned dose check; do not choose size from results. Passing score alone never implies reliable choice changes. No claim about algorithm storage.",
}
SIGNED = {
    280270: "397d709f171f0e4e85fe2e5a6bf6ffae727ccbcf21befa41891e4b9f47e37a2c",
    280271: "1bb7ee3a6c05786ce1b0f6b43b943cba298ed8bf945f46e413cc9888e7026a22",
}
