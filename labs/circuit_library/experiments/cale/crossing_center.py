"""253. Separate common translation from letter contrasts without using test labels."""

from experiments.cale import crossing_plan as p
from experiments.cale import lab_plan, preflight, readmap, trio_plan
from experiments.cale.causal_stats import check

PANELS = {
    s: f"crossing-253{chr(97 + i)}"
    for i, s in enumerate((*trio_plan.COHORTS["237"], *trio_plan.COHORTS["238"]))
}
RULES = {
    "fit": p.old.FIT,
    "pilot": p.PILOT,
    "seeds": list(PANELS),
    "sites": p.old.SITES,
    "maps": p.MAPS,
    "time": "Specified after the historical 250 pilot, during 251a physical execution, before inspecting its edited scores. Does not change either confirmatory study.",
    "sources": "Recover uncentered pre-V inputs at position 55 on the earlier 237 and 238 panels. Replay every native choice score and the two internal endpoints. Require bitwise equality of the 237 R-L training contrasts with the archived tensors. Keep absolute states private.",
    "center": "Compute mu from the 192 native first-slot states from 237 only, each first letter equally represented. Use the 237 contrast fit P,T without refitting. For each stored BF16 map form E=W_edited-W and the fixed offset b=E mu in FP64. Test relative to both no correction and a reversed correction. No bias or state from 238 may change b.",
    "prediction": "The centered-prototype arithmetic of 249 need not hold on uncentered inputs. Compare E x, E x-b and E x+b to the desired W(c_target-c_source) on individual native inputs. Report RMS error normalized by the RMS desired displacement, globally and per source letter, for every layer and map. Separately compare to the displacement between the actual empirical native means. Controls use the same definitions. Report E mu relative to the desired displacement and the direction cosine with the desired signal for each letter.",
    "scope": "Calibration diagnostic, then transport to historical 238. This is not evidence of changed choices or of an intact downstream computation. A common offset cannot change the difference between two states evaluated on the same input pair. Explore centering only if all three maps have lower pooled expected-direction squared errors on both panels than no correction and wrong sign. Use no result to change 251/252.",
}


def verify(root):
    hashes = {}
    for seed, panel in PANELS.items():
        for j in range(3):
            name = f"{panel}/calib-{j}.json"
            r = preflight.read(root / name)
            _, old = readmap.read(root, seed, j)
            check(
                r["seed"] == seed
                and r["job"] == j
                and r["rules"] == lab_plan.digest(RULES)
                and r["parent"] == lab_plan.digest(old),
                "center source",
            )
            check(
                r["blocks"] == old["blocks"]
                and r["scores"] == [x["clean"] for x in old["rows"]],
                "score mismatch",
            )
            check(
                set(r["private"]) == set(map(str, p.old.SITES))
                and all(len(bytes.fromhex(h)) == 32 for h in r["private"].values()),
                "fingerprints",
            )
            hashes[name] = lab_plan.digest(r)
    return hashes
