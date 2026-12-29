"""Test a list-to-options causal link at sites discovered on independent lists."""

from experiments.cale import causal_partition as previous
from experiments.cale import lab_plan, preflight

NAME = "linepath-56"
SEED = 280098
weight = previous.weight
project = previous.project
ARMS = (
    "base",
    "noop",
    "send",
    "rotated",
    "via",
    "hold",
    "replay",
    "axis_ctrl",
    "relay",
    "drop",
    "restore",
    "ctrl",
    "relay_hold",
    "relay_via",
    "relay_ctrl",
    "relay_axis_ctrl",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "New 48 lists after depthscan-55. Natural matched Korean right first, both endings. Post-L19 swap only source list line with matched rotated control as depend-54. Use ONLY the changes caused by that intervention for subsequent relays, never a new phrase donor. All scores paired same batch.",
    "link": "At post-L23 send only the induced displayed options line to clean execution. Also clamp it to clean in swap execution and restore exactly. Require positive baseline gain, swap, swap minus absolute source rotation, relay, relay minus absolute matched row rotation (257 coordinates, norm within 3%), and swap minus clamp. Require in each direction and ending.",
    "axis": "At L21 H30/31 four final digits use fixed English component. Send it alone (via), subtract (hold), recover exactly (replay). Relay at L23 the effects of via, hold and norm-matched orthogonal component control onto clean. Stronger serial claim additionally requires via above absolute orthogonal control, send minus hold, relay minus relay_hold, relay_via positive and above both absolute relay of orthogonal control and absolute matched rotation of relay_via change. No claim of necessity from reconstruction.",
    "criteria": "Rank one only, all directional terms positive with paired 95% lower >0 and two positive panel means (10000 draws recenter-45). Report strict bidirectional endpoint flips per condition vs rotated controls. Separately test relay minus half of send. All switches descriptive.",
}


def rows():
    data = previous.rows(SEED)
    for r in data:
        r["id"] = r["id"].replace("partition-", "linepath-")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
