# Stage 16 · Do random masks reproduce the earlier result?

[Previous study](LIBRARY.md) · [Statistics, hashes and seed scores](evidence/replication-report.json) · [Item choices](evidence/replication-choices.json) · [CPU analysis](experiments/cale/replication_report.py)

**The earlier 74.5% did not replicate on the new panel.** Seed 702 scored 69.0%. The 30 new random masks averaged 66.11%, compared with 73.7% for the original and 70.7% for the packed parent. Even the highest fresh score was 70.2%. We retained the existing parent.

![Accuracy of 30 new draws, the original and three other controls](evidence/replication.svg)

## Design

On the previous panel, a single draw (seed 702) scored 745/1,000 against 747 for the original. We regenerated its mask byte for byte and reran it on new questions. We separately sampled seeds 16001 through 16030. Only these 30 draws enter the mean.

Each draw selects 2,005,402 channels from the 2,359,296 channels in the existing 55% pruned parent. All 40 × 256 layer and expert counts match those in the earlier arithmetic mask. The shared core is optional. Earlier activation-based choices still determine the eligible pool and the counts. The experiment tests channel identity conditional on both constraints.

Every condition uses the same BF16 text path and batch layout. We mask intermediate channels without training. We select the largest next-token score among A–D with reasoning off. The 34,000 predictions represent 34 conditions on 1,000 shared questions. These are multiple-choice results. They do not establish free-response quality, storage savings or runtime acceleration.

## Results

| Correct answers | Math | Geography | Sorting | Logic | Python | Total |
|---|---:|---:|---:|---:|---:|---:|
| Original | 105 | 198 | 200 | 133 | 101 | 737 |
| Packed parent | 91 | 199 | 200 | 135 | 82 | 707 |
| Arithmetic mask | 94 | 173 | 200 | 123 | 84 | 674 |
| Earlier seed 702 | 84 | 175 | 200 | 142 | 89 | 690 |
| Mean over 30 draws | 83.03 | 167.30 | 200.00 | 129.70 | 81.03 | 661.07 |
| Draw range | 55–108 | 145–176 | 200–200 | 101–152 | 66–102 | 606–702 |

The 30-draw mean had a 95% interval of 64.13% to 68.10%. The sample standard deviation across draws was 2.49 percentage points. Of 30 draws, 0 reached the old 745-answer reference and 0 matched or exceeded the original on this panel.

### Paired differences

| Fresh mean minus control | Difference (pp) | Paired 95% interval (pp) |
|---|---:|---:|
| Original | −7.59 | −10.05 to −5.05 |
| Packed parent | −4.59 | −6.82 to −2.41 |
| Arithmetic mask | −1.29 | −3.45 to +0.99 |
| Earlier seed 702 | −2.89 | −4.98 to −0.77 |

The lower one-sided 95% bound versus the original was −9.69 points. The mean failed the tolerance test. The arithmetic mask led the fresh mean by 1.29 points, but the interval for that comparison contains zero. These results do not establish an advantage for activation selection either.

The primary endpoint compares the fresh mean with the original on this panel. A one-sided 95% lower bound strictly above −2 percentage points passes the prespecified tolerance. For 4,000 bootstrap replicates we resampled 30 masks with replacement and independently resampled test items within each domain. All arms share the sampled item indices. Capital pairs were sampled intact within country and state strata. The other differences are exploratory with no multiplicity correction.

### Domain sensitivity

| Domain | Mean minus original (pp) | Exploratory 95% interval (pp) |
|---|---:|---:|
| Arithmetic | −10.98 | −17.52 to −4.67 |
| Geography | −15.35 | −19.83 to −11.08 |
| ↳ National | −12.47 | −18.10 to −6.87 |
| ↳ US state | −18.23 | −25.20 to −11.93 |
| Sorting | 0.00 | 0.00 to 0.00 |
| Logic | −1.65 | −8.70 to +5.37 |
| Python | −9.98 | −15.87 to −4.13 |

Geography accounts for 30.7 of the 75.93 net lost answers relative to the original, about 40%. Every condition scored 200/200 on sorting. This ceiling limits the information that section contributes about differences between masks.

On 337 questions all 30 masks answered correctly. All missed 29. On the remaining 634 items the choice of mask changed whether the answer was correct. Averaged over all 435 pairs, masks agreed on the selected letter 69.95% of the time.

## Scope and sources

Five domains each contribute 200 English four-choice questions, with 50 correct answers in each option position. None of the prompts are identical to any of the preceding 1,150 practice, development or test prompts. We kept the original task families. This time we shuffled the logic distractors to remove a cue from their relative order.

The geography stratum uses 50 new [country–capital pairs](https://www.noctatlas.com/atlas/en/countries-and-capitals) and 50 [US state–capital pairs](https://www.50states.com/tools/thelist.htm) in both directions. The previous study used 100 national capitals. The item mix and batch layout changed, so 74.5% is a historical reference. The same-panel comparison is the primary test. Narrow templates limit generalization.

### Open question

The same seed 702 went from 745 to 690 correct. The net changes were −21 on arithmetic, −16 on geography, 0 on sorting, −5 on logic and −13 on Python. We have not measured the 30 new draws on the earlier panel. Replaying the original batch layout with these same masks would help separate the contribution of item selection from seed variability.

## Verify on CPU

Run from `labs/circuit_library` in the [CPU environment](README.md). The verifier regenerates each mask, checks the frozen hashes and reconstructs the statistics from the published choices. It does not rerun inference.

```sh
python -m experiments.cale.replication_report evidence
python -m pytest -q tests/test_cale_replication.py
python -m experiments.cale.replication_figure evidence results.svg
```

## Reproduce on GPU

Use the [pinned GPU environment](REPRODUCE.md), the original local checkpoint and the [55% packed parent](PACKED.md). The example uses Bash and physical GPUs 0, 1 and 2. Adjust those IDs for your machine. Each process needs at least 13.25 GiB of free GPU memory. The workers keep up to 16 GiB of intermediate states per process on the host, in addition to the shared memory-mapped weights and other runtime allocations.

The experiment fixed the panel, rules and mask hashes before inference under digest `330767f555c672f6b23711fc02b8c8a326c5cdf9a6fc60c8efd18ad24ac0a2cc`. We split the panel round-robin into 334, 333 and 333 items and sorted each shard by prompt length with batches up to 24. One worker ran the last draw in a second pass to fit the host memory budget. On three L40S devices, the longest worker took 806.9 seconds including loading. The largest peak allocation reported by PyTorch on any worker was 7.09 GiB.

```bash
set -euo pipefail
D=results/replication-16
P=results/physical-5/55-blend
SOURCE=models/Qwen4-35B-A3B/c93e56b88723044caa5fb44d752795e41f7a0cc8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0
export OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
python -m experiments.cale.replication "$D" evidence
gpus=(0 1 2)
pids=()
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=${gpus[$i]} python -m experiments.cale.replication_gpu "$D" "$P" "$SOURCE" "$i" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -m experiments.cale.replication_report "$D/export" --study "$D" --evidence evidence
```

Use a fresh run directory for a new trial. To resume a stopped trial, retain its frozen inputs and rerun the workers without repeating the freeze step. A worker checks the signature and batch identity before reusing a completed group. GPU kernels and library versions can change individual predictions. The public files contain no model weights or raw logits.
