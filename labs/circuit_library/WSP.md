# Stages 5–8 · Can sparse edits repair the packed checkpoint?

[한국어](README.ko.md) · [Audit](evidence/wsp-audit.json) · [Item scores](evidence/wsp-items.json) · [Cue follow-up](evidence/wsp-cue.json) · [Follow-up items](evidence/wsp-cue-items.json) · [Six overlays](evidence/wsp-masks.zip)

Keep the packed checkpoint and use the final-answer cue for arithmetic with reasoning off for capitals and sorting. This passed all four targets. Adding the 98% overlay also passed in the follow-up. It took 43.85 seconds versus 49.92 on the legacy items but 34.36 versus 23.23 on the guard. There is no consistent speed advantage for the overlay.

## Legacy panel of 40 questions

| Condition | Content | Strict | Cut | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Original, archived | 40 | 39 | 0 | 5,443 | — |
| Packed baseline | 40 | 32 | 0 | 10,096 | 105.85 |
| Reasoning off | 40 | 37 | 0 | 6,992 | 80.42 |
| Strong edit | 39 | 29 | 1 | 10,261 | 131.04 |
| Random edit | 40 | 31 | 0 | 10,184 | 96.13 |
| Digits only | 20 | 20 | 0 | 4,426 | 51.50 |
| Strong edit + digits | 20 | 20 | 0 | 4,285 | 40.46 |
| 98% blend + off | 39 | 36 | 0 | 6,197 | 75.91 |
| Cue | 40 | 40 | 0 | 4,537 | 49.92 |
| 98% blend + cue | 40 | 40 | 0 | 4,352 | 43.85 |

The original score is historical. Rerunning the packed reader reproduced 10,096 tokens, 40 content and 32 strict. Its two batches took 105.85 seconds versus 84.85 previously. Within the new run, switching to `off` used 30.74% fewer tokens and took 24.02% less time. Independently, removing bold markup around a final integer would give the old reader 40 strict with the same token cost. This is a formatting effect.

The two selected layers were 39 and 26, indexed from zero. The stronger sparse edit lost a capital question to the token cap. The mixed mask lost arithmetic item 13. Both were rejected. The follow-up used a different generation rule. Both follow-up recipes passed, including the overlay previously rejected under the original rule. No selection was revised after seeing the guard.

## Fresh guard of 18 questions

| Condition | Arithmetic | Capitals | Sorting | Content | Strict |
|---|---:|---:|---:|---:|---:|
| Packed baseline | 6 | 5 | 6 | 17 | 12 |
| Reasoning off | 6 | 6 | 6 | 18 | 16 |
| Strong edit | 6 | 5 | 6 | 17 | 14 |
| Random edit | 6 | 5 | 6 | 17 | 12 |
| Arithmetic 85% | 6 | 6 | 6 | 18 | 17 |
| Capitals 85% | 0 | 6 | 6 | 12 | 12 |
| Sorting 85% | 5 | 4 | 6 | 15 | 13 |
| 98% blend + off | 6 | 5 | 6 | 17 | 16 |
| Random 98% + off | 6 | 6 | 6 | 18 | 16 |
| Cue | 6 | 6 | 6 | 18 | 18 |
| 98% blend + cue | 6 | 6 | 6 | 18 | 18 |

All three specialist masks passed their own six items. The capital specialist failed all six arithmetic items. The sorting specialist still answered five arithmetic items correctly. The masks shared 1,496,159 channels. Their union retained 2,353,075 of the packed parent's 2,359,296 channels. This small study cannot establish knowledge erasure.

The 95% and 98% compositions both missed a development sorting item. The latter went forward as a diagnostic comparison. Neither qualified for promotion. The baseline's sole guard content loss came from the exact-name distinction between [Luxembourg](https://european-union.europa.eu/principles-countries-history/eu-countries/luxembourg_en) and [Luxembourg City](https://luxembourg.public.lu/en/society-and-culture/territoire-et-climat/territoire.html). Accepting that alias post hoc raises the baseline, strong edit and mixed mask to 18/18 each. Frozen scores and promotion decisions remain unchanged.

## How the trial works

1. **Observe.** Replay 15 natural completions and five arithmetic forks. Record the squared SiLU-gated activation multiplied by the squared router weight, averaged first across generated tokens and then across five questions per domain. Exclude prompt positions and padding. Compare signed post-reasoning activations on the same arithmetic prompts. Rank both continuations at a shared prefix. The fork forces the output grammar and can lead to a wrong answer.
2. **Intervene.** Project the contrast through each layer's output rows. In each of the two layers with the largest norm, select 32 rows by signed contribution. For direction `u` and output vector `v`, try `v − α(v·u)u` with α of 0.5 and 1.5. A fixed-seed control changes the same rows along random directions with matched per-row norms before rounding. Check scope, shape, nonzero BF16 changes, finiteness and smoke logits. Save sparse versions privately. On exit from each intervention, restore the original rows and compare them exactly.
3. **Extract.** Rank the 2,359,296 surviving routed channels separately for arithmetic, capitals and four-integer sorting. Try keeping 85% and then 95% if needed. Require at least three of four correct on the target development task, no previously correct item lost and no new truncation. Test each candidate on all three domains.
4. **Compose.** Give each accepted specialist one vote per retained channel. Break ties by the sum of square-root energies normalized to each domain's peak. Keep 95% or 98% of the packed checkpoint. Compare the selected mixture with a random overlay of identical size. These are runtime masks. They do not shrink the existing checkpoint or imply faster kernels.

The [WSP-Harness](https://github.com/jpacifico/wsp-harness) adaptation uses selected MIT-licensed policy, pass-accounting and paired-statistics code. The [license](experiments/cale/WSP-LICENSE.txt) and source blob are included. This implementation runs a fixed, offline, inference-only Python workflow. It does not run the upstream autonomous agent or a security sandbox. Budgets count generation batches, smoke tests and individual replay requests, not decoder steps. File digests and a single-owner lock catch accidental changes. They do not protect against a privileged operator.

### Evaluation

- Development uses 12 separate items. The choice is sealed before scoring 18 new items, six per domain. The guard may veto the choice. It cannot choose another candidate. The prior 40-item benchmark measures regression and throughput, with 20 arithmetic and 20 capital questions. The original and prior reader scores come from archived records.
- Content checks the designated answer lines. Strict checks the last line under the study scorer. Both withhold credit on truncation. `formatted` only strips bold markup from an integer on the last line. Its generation time is inherited. `off` changes the reasoning template. `brief` asks for one or two digits after arithmetic reasoning and uses `off` elsewhere. The digit bound is specific to these divisors. No decoder receives answer keys.
- The first technical pilot hit the limit on all five constrained arithmetic answers. The paired run stops at a delimiter or two digits and uses identical prompts for the activation contrast. A separate follow-up, registered before opening the guard, inserts a constant final-answer cue before the digits. It evaluates the packed parent and the development-selected mask without a sparse patch. These results cannot retroactively change the main choice.
- The target on the legacy panel is 40 content, at least 39 strict, at most 5,500 generated tokens and at most 60 seconds. Count generated tokens before EOS. Timings cover one greedy run per condition, after loading, including any forced output tokens. Length and runtime can differ because each batch waits for its longest answer. When moving from 18 to 20 items in the follow-up, one batch failed to allocate 40 MiB. Its request stayed charged. We cleared unused cache between batches, increased the per-process cap from 12.65 to 12.80 GiB per GPU and resumed on a reloaded reader. The 18-item score was preserved. The panels are small. The release decisions apply only to this study.

### Reproduction

Run from `labs/circuit_library` after the [packed evaluation](PACKED.md) and [cross-domain study](REPRODUCE.md). Use a new output directory for each experiment. The verifier uses item scores and binary masks. Raw responses, prompts from the private panels, model weights, activation arrays and patches stay out of the public archive.

```sh
python -m experiments.cale.wsp_library evidence
python -m experiments.cale.wsp_library evidence --find 19 30 280
```

Re-running generates fresh disjoint panels and may select different candidates. The two legacy paths must refer to the same checkpoint lineage. Use three available GPUs and the pinned GPU environment.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2
P=results/physical-5
W=results/wsp-new
R=results/cross-domain-4/baseline
python -m experiments.cale.wsp_worker "$P/55-blend" "$W" freeze
python -m experiments.cale.wsp_cue "$W"
python -m experiments.cale.wsp_worker "$P/55-blend" "$W" all
python -m experiments.cale.wsp_cue "$W" --packed "$P/55-blend"
python -m experiments.cale.wsp_audit "$W/export" --inputs "$W" "$P" "$R"
python -m experiments.cale.wsp_cue "$W" --audit "$W/export"
cp evidence/qwen4-cross-masks.zip "$W/export/"
python -m experiments.cale.wsp_library "$W/export" --export-from "$W"
```

Use the archive corresponding to your actual parent mask in the final two steps. The published archive only works with its own 55% blend. `observe`, `search` and `guard` can run separately in that order. Rerunning an unchanged, interrupted phase uses completed batches and charges new requests against the remaining budget.
