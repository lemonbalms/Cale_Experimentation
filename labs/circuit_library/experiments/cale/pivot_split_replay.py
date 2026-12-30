"""342–343. Numerical replay only. Keep the original two cohorts and every outcome."""

from experiments.cale import pivot_split as p

AUDIT = {
    "original": "ceccbd233b7276ff5c11389c47aa165d67e780aecc5fe6fd54d86d44dfc54e9d",
    "groups": ["342", "343"],
    "cause": "A strict redundant audit of intervention length failed for 340/341. No change to prompts, treatment, scoring, controls or thresholds. Never add these repeated prompts to sample size.",
    "test": "Keep the 16-arm reduction. Independently recompute lengths from the actual written vectors in two-arm layout used for the matched controls, at positions 2 and 7:9 only. Require exact equality to those recorded during control creation, including both expanded goal copies. Require exact equality of ALL other original records, including every logit recorded, every 16-arm norm and the full original control audit. Preserve and count original discrepancies; reject a change greater than one adjacent float32 step. A failed original audit stays failed. Label any replay interpretation as a numerical follow-up.",
}


class Study(p.Study):
    def __init__(self):
        super().__init__("exchange")
        self.GROUPS = tuple(AUDIT["groups"])

    def metadata(self, job):
        spec = super().metadata(job)
        p.check(spec["plan"] == AUDIT["original"], "source plan")
        return spec | {"audit": p.lab_plan.digest(AUDIT)}
