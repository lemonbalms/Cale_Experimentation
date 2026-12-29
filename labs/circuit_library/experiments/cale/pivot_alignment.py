"""336–337: repeat the column comparison with identical upstream batch composition."""

from experiments.cale import pivot_conduit as p

ALIGNMENT = {
    "source": "eae23e5668b3b115c18986a3e668b50ed47f2363dd6dd42003f4426578167d29",
    "groups": ["336", "337"],
    "reason": "A pre-specified cross-run exact equality check failed on 334/335. Preserve that failure. This is a numerical control, not new independent sampling.",
    "layout": "Run the exact conduit batch for layers 32 and 33. At entry to 34 replace duplicate companion arms 13,14, including both histories, by copies of clean arm 0 for native.off and native.other. Keep the diagnostic records of the two discarded duplicates. Run columns from layer 34 on.",
    "checks": "Require exact common calibration, natural, path energies, formula and effective upstream dose records vs conduit. Retain all mismatches. Report downstream score drift independently. The column intervention must meet the original tests in BOTH layouts for a joint margin or win result. Require exact upstream matching in the repeat. No new acceptance from selecting one layout or excluding failed pairs.",
}


class Study(p.Study):
    def __init__(self):
        super().__init__("columns")
        self.GROUPS = tuple(ALIGNMENT["groups"])

    def metadata(self, job):
        meta = super().metadata(job)
        p.check(meta["plan"] == ALIGNMENT["source"], "alignment plan mismatch")
        return meta | {"alignment": p.lab_plan.digest(ALIGNMENT)}
