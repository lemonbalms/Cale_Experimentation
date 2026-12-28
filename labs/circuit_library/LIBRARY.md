# Stages 9–15 · Testing the shared circuit hypothesis

[Scores and paired intervals](evidence/library-report.json) · [Choice labels](evidence/library-choices.json) · [Masks](evidence/library-masks.zip) · [Earlier study](WSP.md)

**Decision**  The independent bundle remains experimental. The new offline text bundle occupies 41.86 GiB. It answered 710 of 1,000 items correctly, compared with 692 for the packed parent and 747 for the full text path. Its difference from the full model was −3.7 percentage points (paired 95% interval −6.5 to −1.0), outside the two-point tolerance. The largest net loss was on Python expressions, down 32 answers. No training was involved.

## 1,000 held-out questions

Five English template families supply 200 questions each. Each correct letter occurs 50 times per domain. The capital tasks use 100 country–capital facts in both directions and can revisit facts seen in earlier studies. Sorting has three adjacent-swap distractors. Logic uses comparisons of four heights. The code items use Python indexing and reverse slices. No generated code is run. For scoring, the model sees only the question and four options with the same prompt and reasoning off. Each score is the largest of the four raw next-token letter logits. No partial credit or answer normalization applies.

| Condition | Math | Capitals | Sort | Logic | Code | Total |
|---|---:|---:|---:|---:|---:|---:|
| Full BF16 | 106 | 200 | 200 | 130 | 111 | 747 |
| Packed BF16 | 92 | 200 | 200 | 132 | 68 | 692 |
| Common only | 55 | 181 | 189 | 96 | 59 | 580 |
| Core-size control | 53 | 181 | 191 | 94 | 40 | 559 |
| Remove common | 54 | 68 | 50 | 40 | 46 | 258 |
| Arithmetic-size control | 105 | 191 | 200 | 147 | 102 | 745 |
| Earlier 98% blend | 91 | 200 | 200 | 133 | 74 | 698 |
| Earlier shuffle | 90 | 200 | 200 | 141 | 83 | 714 |
| Arithmetic | 95 | 189 | 200 | 106 | 92 | 682 |
| Capitals | 50 | 200 | 190 | 106 | 52 | 598 |
| Sorting | 88 | 192 | 200 | 110 | 84 | 674 |
| Extracted logic | 54 | 199 | 199 | 135 | 81 | 668 |
| Extracted code | 92 | 198 | 200 | 141 | 73 | 704 |
| Question routing | 94 | 200 | 200 | 137 | 77 | 708 |
| Matched random extension | 95 | 200 | 200 | 137 | 77 | 709 |
| Matched extension with fallback | 95 | 200 | 200 | 137 | 68 | 700 |
| Routing with fallback | 94 | 200 | 200 | 137 | 68 | 699 |
| Mixed expert rows | 91 | 200 | 200 | 137 | 79 | 707 |
| INT8 expert rows | 89 | 200 | 200 | 133 | 74 | 696 |
| INT8 experts and lookup | 86 | 200 | 200 | 131 | 72 | 689 |
| Mixed and INT8 lookup | 91 | 200 | 200 | 137 | 77 | 705 |
| Mixed routes and INT8 lookup | 96 | 200 | 200 | 130 | 76 | 702 |
| Recipient packed | 84 | 200 | 200 | 130 | 80 | 694 |
| Recipient core | 54 | 183 | 186 | 93 | 49 | 565 |
| Arithmetic transplant | 102 | 191 | 200 | 119 | 102 | 714 |
| Placebo transplant | 96 | 193 | 200 | 121 | 81 | 691 |
| Combined routed estimate | 96 | 200 | 200 | 130 | 77 | 703 |
| Split fixed, same batches | 88 | 200 | 200 | 131 | 76 | 695 |
| Split routed, same batches | 100 | 200 | 200 | 135 | 76 | 711 |
| Split routed, test batches | 94 | 200 | 200 | 136 | 80 | 710 |
| Fused fixed, same batches | 91 | 200 | 200 | 137 | 76 | 704 |
| Final routed, same batches | 95 | 200 | 200 | 129 | 76 | 700 |
| Final routed, test batches | 97 | 200 | 200 | 134 | 79 | 710 |

The probes are narrow. The model can use visual or linguistic regularities in the options. Choice accuracy and earlier free-response scores are not directly comparable. Timing the three concurrent shards measures the entire group of interventions. It does not provide latency per variant.

## Findings and controls

- **9 and 11.** Each decoder layer visits the same inputs for every arm, with the original BF16 routed weights streamed from the pinned checkpoint. The original text path and the packed subset share the same other weights. The common set is the 1,496,159-channel intersection of the three earlier specialists. Removing it leaves 863,137 channels. Removing that many channels changes capacity. The matched comparison keeps the same count as the common set in each layer and expert. The common set led by 2.1 percentage points with a paired 95% interval of −0.5 to +4.8. Evidence for a unique reasoning core is inconclusive.
- **10.** A question-only nearest-neighbour classifier uses character trigrams. Calibration templates have substantial overlap with the test language. Each specialist falls back to the packed set if it loses more than one net correct answer on its 20 development items. The initial gated score combines the paired predictions under this rule. The independent process actually dispatches requests in the model. A top similarity below 0.2 or a lead below 0.03 sends a request to the packed model. The classifier identified all 1,000 templated test questions correctly. Routing scored 708 versus 709 with random extensions of the core. The fallback rule produced 699 versus 700 with matched random extensions.
- **12.** Each layer keeps the highest-scoring quarter of its surviving channels in BF16. Each remaining gate, up and down vector gets a signed INT8 encoding and its own FP32 scale. The embedding table has a separate INT8 comparison. Kernels accumulate using the existing model path after reconstruction to BF16. There is no claim of native INT8 compute acceleration. Mixed precision plus lookup scored 705, a difference of +1.3 points relative to the packed parent (95% interval about −0.1 to +2.7).
- **13.** The recipient uses the [pinned OpenCode attention adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted/tree/2061455faf2a0d76ee08075506418a3b074d443a) over the same backbone. Forty attention projections change. In the INT8 common-core recipient we activate full BF16 arithmetic rows outside the core. Placebo rows have the same layer and expert counts. Adding 509,243 donor channels raised the recipient score from 565 to 714. The placebo reached 691. The paired difference was +2.3 points overall (95% interval +0.1 to +4.4) and +3 points on arithmetic (about −2 to +8). No unrelated architecture was tested.
- **14.** Ten unlabeled practice inputs per task provide route-weighted activation energies. Retain the core and add the highest-energy remaining channels up to 85% of the packed parent. Logic tied its parent at 14/20 on development. The new code specialist scored 8/20 against 11/20 for the parent, so code requests fell back.
- **15.** The independent text runner contains shared weights, 40 mixed-precision expert shards, quantized lookup data, routing masks, examples, tokenizer, config and local inference code. Its 57 files total 44,951,616,196 bytes excluding the manifest, 42.55% below the earlier 78,246,581,197-byte packed folder. This includes dropping the vision and multi-token prediction weights. The runner scored 4/10 on two free responses per task with case and outer whitespace ignored. Markdown emphasis alone cost three exact matches. The remainder probe contained a conflicting result. The height comparison and Python probes each included one incorrect answer.

Intervals resample matched items 4,000 times within each domain. Both directions of a capital fact stay together. A lower one-sided 95% bound greater than −2 percentage points passes the prespecified tolerance. These are exploratory comparisons with no multiplicity correction. Timing is one run on shared hardware. The evidence contains no model weights or raw free responses.

### Controls worth repeating

A single random draw from the packed channels, matching the arithmetic mask's count in every expert and layer without requiring the shared core, reached 745. The arithmetic mask reached 682. The random draw's difference from the original was −0.2 points (95% interval −3.2 to +2.7, one-sided lower bound −2.7). It missed the tolerance. This exploratory contrast needs multiple seeds and a new evaluation panel.

We also checked numerical sensitivity after scoring. With the same static mask and batch layout, computing gate and up separately agreed with the mixed-precision reference on 894/1,000 choices. Combining both projections in one matrix multiplication raised agreement to 999/1,000. The final runner uses this layout by default. `--split` recreates the earlier control. With routing and matching batches the final runner agreed with the combined policy estimate on 985/1,000 and scored 700. Changing to test-only batches changed 110 individual choices and gave 710 correct (+1.8 points relative to packed, 95% interval +0.1 to +3.5). Only the latter layout was used for the main independent score.

Three L40S devices took 9.72 s to load and 77.73 s to complete 1,000 four-way items and 10 free responses. Peak PyTorch allocations were 10.13, 9.40 and 9.77 GiB. One L40S streaming from host memory took 15.46 s to load and 23.45 s to process a single batch of five choices under file tracing, peaking at 7.38 GiB. The two configurations returned identical records on that batch. A consumer GPU was not tested.

## Verify without a GPU

Run in the circuit library directory using the CPU environment from [README](README.md).

```sh
python -m experiments.cale.lab_verify evidence
python -m pytest -q tests
```

## Run from an existing study

Use the prior [packed model](PACKED.md) and the public mask archives in `evidence/`. The exact earlier masks are required because the experiment tests their intersection. Use three available GPUs numbered 0, 1 and 2 on this machine (adjust the indices as needed) and the pinned GPU dependencies. The default path for `SOURCE` matches the [packed study](PACKED.md). Set it to your original local Qwen4 checkpoint if it differs. Install `strace` for the Linux file-open audit. Keep the model and its license locally. Download the receiver's two **data files** at the pinned revision into the new work directory. The script checks their hashes before loading them.

```sh
SOURCE="${SOURCE:-models/Qwen4-35B-A3B/c93e56b88723044caa5fb44d752795e41f7a0cc8}"
D=results/library-9
P=results/physical-5/55-blend
export D P SOURCE
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python -m experiments.cale.lab_plan "$D" evidence
hf download harness-hub/Qwen4-35B-A3B-opencode-adapted adapter_config.json adapter_model.safetensors --revision 2061455faf2a0d76ee08075506418a3b074d443a --local-dir "$D/recipient-adapter"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m experiments.cale.lab_quant "$P" "$D/table"
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python -m experiments.cale.lab_stream "$D" "$P" "$SOURCE" "$i" &
done
wait
python -m experiments.cale.lab_adapt "$D"
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python -m experiments.cale.lab_next "$D" "$P" "$SOURCE" "$i" &
done
wait
python -m experiments.cale.lab_report "$D"
python -m experiments.cale.lab_export "$D" --packed "$P"
python -m experiments.cale.lab_export "$D"
```

The final bundle runs offline in a compatible environment. Its default reader uses three GPUs. The one-GPU mode maps weights on the host and streams selected rows.

```sh
export CUDA_VISIBLE_DEVICES=0,1,2
cd "$D/standalone"
unset PYTHONPATH
export HF_HOME="$PWD/../empty-cache"
mkdir -p "$HF_HOME"
python -B lab_runtime.py --verify
python -B lab_runtime.py --stream --ask 'Which city is the capital of Spain?' --choices London Madrid Rome Lima
strace -qq -f -e trace=open,openat,openat2 -o ../open.log python -B -s lab_runtime.py --split --stream --input ../sample.json --output ../single-results.json
python -B -s lab_runtime.py --split --input ../challenge.json --output ../standalone-results.json
strace -qq -f -e trace=open,openat,openat2 -o ../aligned-open.log python -B -s lab_runtime.py --stream --input ../sample.json --output ../aligned-single.json
python -B -s lab_runtime.py --input ../challenge.json --output ../aligned-results.json
```

To repeat the batch controls from this directory, restore the original shard ordering using only question IDs, prompts and options. A different batch can change the scores for a particular item. The verifier requires the same five items on both device configurations. It records differences between batches separately.

```sh
python - <<'PY'
import json
from pathlib import Path
base = Path("..")
items = json.loads((base / "questions.json").read_text())
public = [{k: q[k] for k in ("id", "question", "options")} for q in items if q["panel"] != "practice"]
(base / "ordered-inputs.json").write_text(json.dumps(public))
PY
python -B -s - < ../../../experiments/cale/lab_parity.py
python -B -s - < ../../../experiments/cale/lab_fusion.py
python -B -s - --aligned < ../../../experiments/cale/lab_parity.py
cd ../../..
python -m experiments.cale.lab_verify "$D/export" --study "$D"
```

The independent test used the local Python environment with a fresh offline cache and an unset `PYTHONPATH`. The file-open check covers the single-GPU run. The reader on one device moves weights from host memory. Three devices keep the compressed expert weights resident and expand the groups needed at each step. The runner is text-only. It does not include the vision tower or multi-token prediction weights.
