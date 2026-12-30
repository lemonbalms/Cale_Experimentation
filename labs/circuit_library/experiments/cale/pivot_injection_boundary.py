"""Companion boundary prediction, separate from the injection gates.

The ABCD exception was seen after scoring dispatch. No injection record was
read when fixing these predictions. Keep all 24 prefixes per stratum and
pair the independent stems by their original draw index within a cohort.
"""

from experiments.cale import lab_plan
from experiments.cale import pivot_injection as p

BOUNDARY = {
    "parent": p.frozen()["plan"],
    "exploration": "354-359 selected ABCD post hoc. Never use it to confirm itself.",
    "confirmation": "360-365, 96 new stems in each of A and B. No new inference jobs. Does ABCD show less live minus fixed than the other three ending families? Repeat for live minus routed. Test each of WXYZ, QRST, JKLM separately versus ABCD. Include a prespecified mean contrast of the three against ABCD.",
    "units": "For each outcome and head pair use registered 12-choice per-stem margin and strict-win effects. Align independent draws by index 0..23 inside each stratum. Sum three differences instead of averaging before testing discrete wins. Never pair or pool cohorts. Retain every sign.",
    "criteria": "Each stratum contrast must clear zero in the raw target and after control subtraction in A and B at .025/512 with both 1.2M lower bounds or the exact discrete lower bound. A general ordering relative to ABCD requires all four contrasts. These extra 64 tests and the two original cohorts must fit in the same family of 512. Do not change the primary gates. A relative deficit does not imply an absolute negative effect or letter causality because stems differ between groups.",
}
if __name__ == "__main__":
    print(lab_plan.digest(BOUNDARY))
