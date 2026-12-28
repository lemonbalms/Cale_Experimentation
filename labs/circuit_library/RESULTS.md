# Evidence from four Qwen4 experiments

The model was Qwen/Qwen4-35B-A3B in BF16 on four L40S GPUs. Each trial used greedy English generation with low reasoning effort and at most 512 new tokens, or a four-option prompt scored without generated reasoning. These tasks differ from the upstream multi-turn tests. The first three studies supplied context for the design of study four.

| Study | Free responses | Choice scores | Finding |
|---|---:|---:|---|
| [1 · Activation](evidence/full-1000-audit.json) | 1,000 | 0 | At 87.5% disabled, five calibration traces yielded 7/20 arithmetic and 0/20 capitals with format allowances. |
| [2 · Direction](evidence/geometry-audit.json) | 840 | 2,480 | At 65%, both activation and direction-aware masks scored 17/20 on arithmetic. |
| [3 · Allocation](evidence/allocation-audit.json) | 760 | 6,320 | At 65%, preserving expert counts gave 56/60 arithmetic across three seeds. Permuting those counts within layers gave 0/60. |
| [4 · Cross-domain](evidence/cross-audit.json) | 680 | 6,320 | At 65%, the advantage of matching the calibration subject appeared in both directions. |

## Matched comparisons in study four

Each set A and B used five fresh calibration prompts per subject. The same 40 held-out questions were reused across conditions. Arithmetic tested the remainder of a product plus an offset. Capital questions required an English city name. Questions were checked against prior rounds for exact prompt overlap. Templates and task vocabulary recur.

| 65% disabled | Arithmetic mask on arithmetic | Capitals mask on arithmetic | Arithmetic mask on capitals | Capitals mask on capitals |
|---|---:|---:|---:|---:|
| A, primary | 18 | 0 | 2 | 19 |
| B, new calibration | 13 | 0 | 1 | 20 |
| A, equal prefix lengths | 20 | 0 | 1 | 19 |
| A counts, random 101 | 19 | 0 | 0 | 20 |
| A counts, random 202 | 16 | 0 | 1 | 20 |
| A counts, random 303 | 19 | 0 | 1 | 20 |

For A, switching to the matching mask gained 18 arithmetic and 17 capital answers with zero losses in either direction. Exact two-sided paired binomial p-values were 0.00000763 and 0.0000153, without multiplicity correction. The other rows reuse the same questions. Each of the five matched prefixes used the shorter generated length. This left the capital mask unchanged. Each random seed applied one within-expert ordering to both allocations.

## How to read a mask

There are 40 layers × 256 routed experts × 512 channels. The score averages squared, routing-weighted SwiGLU activations over generated tokens within a trace, then averages the five traces equally. The 65% masks each keep 1,835,008 channels. A and B agree on 88.52% of retained arithmetic channels and 81.58% of capital channels. The arithmetic and capital masks from A share 897,340 channels (48.90%). A blend keeps all shared channels plus half of the remaining budget from each subject, in rank order.

```python
from experiments.cale.circuit_library import Library

library = Library("evidence/qwen4-cross-masks.zip")
keep = library.load("65-a-math")
assert keep.shape == (40, 256, 512)
assert keep.sum() == 1_835_008
```

The archive stores bit masks, a revision and an index. A set bit keeps a channel. The loader checks the layout, per-mask SHA-256 and retention counts.

## Scoring and failure modes

The [item table](evidence/cross-items.csv) records binary scores, counts and the gold answer. A blank field indicates an unmeasured outcome. The [grader](experiments/cale/heldout.py) checks the following.

- **Content** accepts designated answer lines after limited formatting normalization and rejects conflicting candidates. **Strict** checks the last line after case, accent and whitespace normalization. A missing final answer or generation limit receives no credit.
- **Both** requires the right option under both rotations. Tied logits count as wrong. The original scored 0/20 on this arithmetic metric because the protocol suppressed reasoning. Use free responses to assess arithmetic.
- **Limit** identifies runs reaching 512 generated tokens. Of 16 capital timeouts under the arithmetic A mask at 65%, ten answered correctly under both rotations. Evidence of selective generation failure does not establish erasure of knowledge.

The 65% blend scored 38/40 for content and 35/40 for strict format. It timed out on Tanzania and misspelled Bamako for Mali. The 55% blend matched the original content score on these 40 items, with eight bold numbers rejected by strict grading. It generated 10,008 tokens versus 5,443 for the original. No automatic task router was tested. The same 40 questions cannot establish generalization beyond these tasks.
