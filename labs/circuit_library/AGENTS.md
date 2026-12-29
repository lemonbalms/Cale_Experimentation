# Circuit library contributor notes

For 221–223 distinguish prefix probes at position 53 from answer readout at 93. Study 221 reuses 24 old lists. Each subsequent cohort has 96 independent recipient–donor pairs. Check the [fixed-grid protocol](REPRODUCE.md#fixed-expert-grid-and-cross-list-transfer). Preserve the opposite donor answer, sign and permutation controls, and the [failed examples](experiments/cale/BANK.md). Pair-level summaries of correct originals and letter breakdowns are exploratory.

For 219–220 keep the 94-token frame and a single recipient. Require both native cohorts, verify each primary arithmetic mode separately and retain all failures. Follow the [replay instructions](REPRODUCE.md#single-recipient-bracket-tests). Distinguish the post hoc prefix split from the prespecified [position and path tests](experiments/cale/HINGE.md).

For studies 216–218 preserve the target row, eight-row batch and measurement precision. Treat 216 as reuse of 214 and 215, 217 as new BD numbers and 218 as a separate template extension. Check the [count controls](experiments/cale/DRIFT.md) and [replay protocol](REPRODUCE.md#routing-count-replay). Report tied maxima, all-score equality and hidden-state equality separately.

For studies 212–215 keep the failed original studies, token boundary checks, matched eligibility and batch reruns separate. Use the [paired score replay](experiments/cale/SPACING.md) and [protocol](REPRODUCE.md#matched-token-boundaries). Never count a repeated diagnostic as an additional list.

For studies 210 and 211, follow [the recorded score checks](REPRODUCE.md#token-positions-after-the-labels). Preserve the two cohorts and both expert settings. The reciprocal prediction uses study 211 alone as confirmation. Keep tokenizer calibration separate from measured model choices.

## Scope

This directory contains a standalone, zero-training intervention study. Keep the upstream labs independent. Run commands from this directory so `experiments.cale` resolves locally. Keep [README.md](README.md), [README.ko.md](README.ko.md) and the [protocol](REPRODUCE.md) aligned.

## Source and data

- `experiments/cale/cross_domain.py` generates held-out tasks, freezes the study and runs the fourth experiment.
- `cross_masks.py` ranks channels, applies matched controls and packs the masks. `routed.py` scopes model interventions. Keep the router intact.
- `heldout.py` defines grading. `cross_audit.py` reconciles raw runs. `verify_public.py` checks the published tables and masks without a model.
- For the [packed run](PACKED.md), `pack_model.py` exports the snapshot and `packed_eval.py` runs both readers. Keep checkpoint verification, per-layer timings and end-to-end verdicts separate.
- Treat `evidence/` as historical measurements. Keep new runs in `results/`. A changed prompt, scorer, checkpoint or mask budget requires a separate result set.

## Checks

Use Python 3.12 with four-space indentation and snake_case. Run `python -m pytest -q tests` and `python -m experiments.cale.verify_public`. Add regression tests for malformed files, budget changes and mismatched pairings. Check full responses on new runs before interpreting scores. Report content, strict scores and truncation separately.

Do not commit checkpoints, activation arrays, raw generations, credentials or host settings. Preserve the upstream license and keep third-party model terms separate.
