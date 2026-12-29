"""259. Paired Korean endpoint transport, frozen after native-only gate 257/258."""

from experiments.cale import lab_plan, preflight, shelf_plan
from experiments.cale import pivot_gate as gate
from experiments.cale.causal_stats import check

ROOT = gate.p.ROOT
STEMS = ("clean", "code.candidate", "code.control", "reload")
SOURCE = ("prefix", "cue", "bridge", "rot+", "rot-", "undo")
ROUTES = ("send", "hold", "send_linear", "hold_linear", "send_full", "hold_full")
MASKS = ("post", "data", "tail", "pre")
ARMS = STEMS + SOURCE + ROUTES + MASKS
RULES = {
    "id": 259,
    "gate": lab_plan.digest(gate.p.GATE),
    "kit": shelf_plan.KIT,
    "hashes": preflight.read(ROOT / "pivot-native.json")["hashes"],
    "arms": ARMS,
    "scope": "Korean only. Pilot 256 selected boundaries, after seeing unedited scores for both 96-list panels, before either edited panel. No item selection. No code, English, ignored or cross-task transfer inference. Check all eight native scores exactly.",
    "source": "At exit 15 swap only Korean pair positions [-8,0) relative to the first letter, [-8] alone, or [-7,0). Keep the same IDs. Rotate each adjacent channel pair of the full increment by +/-90 degrees in float before BF16 rounding. Undo swap twice and check exact states. Other six rows are untouched sentinels for numerical drift.",
    "path": "Use native and prefix attention outputs as paired donors only at Korean positions [0,18) at 16-19. Send into clean or hold clean in prefix. Linear = 16,17,18. Full = 19. At exit 19 erase every change outside [0,18) for all six. Also retain only [0,18), [0,11), [11,18), or the preceding Korean positions of prefix. No more edits. No cross-batch donors.",
    "criterion": "Every comparison requires both directions in each panel. Compare strict first-token wins and gap over strongest rival. Require a positive corrected lower bound and positive means in every stratum for each outcome, separately for each direction. Additionally require >50% wins over all rivals for positive arms by the same lower bound. Exact discrete and 1200000 x 2 margin draws, 0.025/256 family budget across both panels. All misses count.",
    "hypotheses": "Source flips both ways over clean and both rotations. For joint coding additionally beat each half. For transport require source and post over clean, send over clean and hold, post over hold, and hold original recovery over post. For stage dominance require transport plus send_full over send_linear and hold_linear over hold_full (opposite winner). Compare tail vs data separately. Test weight loss for the original winner in clean and control vs code.candidate separately. Do not infer mediation by the weights.",
}


def native(root):
    report = preflight.read(ROOT / "pivot-native.json")
    check(
        report == gate.main(root)
        and report["eligible"]
        == {"ko": True, "code": False, "en": False, "ignored": False},
        "native gate",
    )
    return gate.verify(root)[0]


def terms(x):
    results = {}

    def add(label, good, others, original=False, absolute=False):
        for side in range(2):
            for metric, field in zip(
                ("wins", "margin"),
                ("native", "gap") if original else ("other", "target_gap"),
                strict=True,
            ):

                def read(arm, field=field, side=side):
                    return x[arm][field][:, 1, side]

                for other in others:
                    results[f"{label}.{good}-{other}.{side}.{metric}"] = (
                        read(good) - read(other),
                        0,
                    )
                if absolute:
                    results[f"{label}.{good}.{side}.{metric}"] = (
                        read(good),
                        0.5 if metric == "wins" else 0,
                    )

    add("source", "prefix", ("clean", "rot+", "rot-"), absolute=True)
    add("joint", "prefix", ("cue", "bridge"))
    add("route", "post", ("clean", "hold"), absolute=True)
    add("route", "send", ("clean", "hold"), absolute=True)
    add("route", "hold", ("post",), original=True, absolute=True)
    add("full", "send_full", ("send_linear",), absolute=True)
    add("full", "hold_linear", ("hold_full",), absolute=True)
    add("tail", "tail", ("data", "clean"), absolute=True)
    add("weights", "clean", ("code.candidate",), original=True)
    add("weights", "code.control", ("code.candidate",), original=True)
    return results


def verdict(results):
    checks = {
        label: all(v["pass"] for k, v in results.items() if k.startswith(label + "."))
        for label in ("source", "joint", "route", "full", "tail", "weights")
    }
    for label in ("joint", "route"):
        checks[label] &= checks["source"]
    for label in ("full", "tail"):
        checks[label] &= checks["route"]
    return checks
