# Reproduce the circuit study

Use the [CPU quick start](README.md) to verify the published artifacts. This checks file hashes, question IDs, the per-item totals, paired comparisons, overlap statistics and retained bits. It cannot independently grade raw generations or recover activation traces from the published scores. The fork excludes model weights, transcripts and the original machine's service orchestration. Historical plan hashes identify the runs that produced the evidence. The public copy has a different source fingerprint after removing host references.

## Position 63 and joint head cuts

Study 821–825 [freezes the four writes into position 63](experiments/cale/pivot_arrival.py) and tests live recomputation at layer 35. Study 826–830 [separates projection, routing and final precision](experiments/cale/pivot_pairgap.py). Its replay uses the 816 primary inputs. Its confirmation panel uses different lists. The protocols and tests below can be checked independently of the measurements. A test skipped because a measurement is absent does not constitute a replication.

Run the [preceding study](#locked-predictions-and-individual-expert-substitutions) first. Keep the original checkpoint, packed layers, intervention file and private 706 and 816 measurements. Use absolute paths for `SOURCE`, `PACKED` and a private `OUT`. Run from this directory with empty destinations.

```sh
set -euC
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dest=experiments/cale/pivot-821
scratch="$OUT/interventions-821"
mkdir "$dest" "$scratch"
python -m experiments.cale.pivot_lagtap_archive "$SOURCE" "$scratch"
for shard in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_arrival_gpu "$dest" "$PACKED" "$SOURCE" "$scratch" "$shard"
done
python -m experiments.cale.pivot_arrival_report
python -m experiments.cale.pivot_arrival_view
dest=experiments/cale/pivot-826
scratch="$OUT/interventions-826"
mkdir "$dest" "$scratch"
for panel in replay new; do
  for shard in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_pairgap_gpu "$dest" "$PACKED" "$SOURCE" "$scratch" "$shard" "$panel"
  done
done
python -m experiments.cale.pivot_pairgap_report
python -m pytest -q tests/test_cale_pivot_arrival*.py tests/test_cale_pivot_pairgap*.py
```

The first report compares score differences and bidirectional changes of the unique winner separately. Open `experiments/cale/pivot-arrival-compare.html` locally. The second report checks restored endpoints and the full-vocabulary additive prediction. Its FP64 check re-reads only the gold and A rows. Keep individual records, generated HTML, tensor archives and private summaries outside public commits.

## Locked predictions and individual expert substitutions

[Study 816–820](experiments/cale/PIVOT_ROUTEATOM.md) · [Results by condition](experiments/cale/PIVOT_ROUTEATOM_TABLES.md) · [Predeclared comparisons](experiments/cale/pivot_routeatom.py)

Run the [previous study](#inherited-positions-and-expert-routing) first. Retain the same checkpoint, packed layers, 706 reference data, 745 intervention, 811 summary and all three 811 measurement files. Each new job checks the prior input manifest and creates a new private intervention archive. Use absolute paths for `SOURCE`, `PACKED` and `OUT`. Run the commands from this directory with an empty destination.

```sh
set -euC
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dest=experiments/cale/pivot-816
scratch="$OUT/interventions-816"
mkdir "$dest" "$scratch"
for shard in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_routeatom_gpu "$dest" "$PACKED" "$SOURCE" "$scratch" "$shard"
done
python -m experiments.cale.pivot_routeatom_report
python -m experiments.cale.pivot_routeatom_view
python -m experiments.cale.pivot_routeatom_compare
python -m experiments.cale.pivot_routeatom_identity
python -m pytest -q tests/test_cale_pivot_routeatom*.py tests/test_cale_pivot_routesplit*.py
git diff --exit-code -- experiments/cale/PIVOT_ROUTEATOM_TABLES.md experiments/cale/PIVOT_ROUTEATOM_IDENTITY.md
```

[Verification](experiments/cale/pivot_routeatom_verify.py) compares all 69 overlapping arms and the router assignments on the old anchor. The [raw audit](tests/test_cale_pivot_routeatom_report.py) rebuilds per-item slot masks and tests from the new inputs. Use PyTorch for hook and restoration tests, and Node.js for the offline script syntax check. The [exploratory lookup](experiments/cale/PIVOT_ROUTEATOM_IDENTITY.md) uses only the first half of the original Korean prompt for discovery and holds out all three prompts on the last half. The primary prediction is `second.mix`. Keep both baseline-route controls and count ties separately. Reconstructing the error set requires the partial executions on each input.

Open `experiments/cale/pivot-routeatom-compare.html` locally. Keep generated HTML, private summaries, raw measurements, and all tensor archives out of the public repository.

## Inherited positions and expert routing

[Incoming positions](experiments/cale/PIVOT_ENTRYSPLIT.md) · [Expert routes and column cuts](experiments/cale/PIVOT_ROUTESPLIT.md) · [Offline comparison](experiments/cale/pivot_routesplit_compare.py)

Follow the [preceding protocol](#complete-suffix-cuts-and-stagewise-recombination) first. Keep the source checkpoint, packed layers, private 706 prefix records, 745 intervention, 781 and 801 summaries, and 801 measurements. Both runners check source and token identities. The routing study replays the earlier 64-prompt reference before evaluating new sets. Its projection edits affect the final row of an in-memory layer and leave the checkpoint unchanged.

Run these commands from this directory. Use absolute paths for `SOURCE`, `PACKED` and a private writable `OUT`. Use a clean destination for each job. A single GPU can run all three shards in sequence.

```sh
set -euC
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for pair in 806:entrysplit 811:routesplit; do
  id="${pair%:*}"
  name="${pair#*:}"
  dest="experiments/cale/pivot-$id"
  scratch="$OUT/interventions-$id"
  mkdir "$dest" "$scratch"
  if [ "$id" = 806 ]; then
    python -m experiments.cale.pivot_lagtap_archive "$SOURCE" "$scratch"
  fi
  for shard in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "experiments.cale.pivot_${name}_gpu" "$dest" "$PACKED" "$SOURCE" "$scratch" "$shard"
  done
  python -m "experiments.cale.pivot_${name}_report"
  python -m "experiments.cale.pivot_${name}_view"
done
python -m experiments.cale.pivot_routesplit_compare
python -m pytest -q tests/test_cale_pivot_entrysplit*.py tests/test_cale_pivot_routesplit*.py
git diff --exit-code -- experiments/cale/PIVOT_ENTRYSPLIT_TABLES.md experiments/cale/PIVOT_ROUTESPLIT_TABLES.md
```

Compare the [position table](experiments/cale/PIVOT_ENTRYSPLIT_TABLES.md) with the [paired audit](tests/test_cale_pivot_entrysplit_report.py). A successful full swap checks that the accounting is complete. Evaluate partial transfers separately. The [routing table](experiments/cale/PIVOT_ROUTESPLIT_TABLES.md) and [independent checks](tests/test_cale_pivot_routesplit_report.py) separate agreement with a mixed intermediate state from agreement with the full intervention. The [replay test](tests/test_cale_pivot_routesplit_replay.py) exercises the expert computation on small tensors. Use PyTorch and Node.js for the optional checks.

Open `experiments/cale/pivot-routesplit-compare.html` locally. Keep per-item results, private summaries, generated HTML, and tensor archives outside public commits.

## Complete suffix cuts and stagewise recombination

[Two-position boundary](experiments/cale/PIVOT_WRITEBRIDGE.md) · [Final read stages](experiments/cale/PIVOT_READSTAGE.md) · [Offline comparison generator](experiments/cale/pivot_readstage_compare.py)

Run the [preceding protocol](#filter-input-exchange-and-fixed-read-directions) first, including its 791 summary and the three private measurement files. Keep the checkpoint and immutable packed layers unchanged. The 796 runner checks the 706 source records and reads the 24 KiB filter archive from the original checkpoint. The 801 runner needs the 745 intervention. It extracts the reference vector again and verifies the old 64-input control against 791. Each study selects new list sets, independently of model outcomes.

Run these commands from this directory. Use absolute paths for `SOURCE`, `PACKED` and a private writable `OUT`. Use a clean destination for each job. A single GPU can run all three shards in sequence.

```sh
set -euC
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for pair in 796:writebridge 801:readstage; do
  id="${pair%:*}"
  name="${pair#*:}"
  dest="experiments/cale/pivot-$id"
  scratch="$OUT/interventions-$id"
  mkdir "$dest" "$scratch"
  if [ "$id" = 796 ]; then
    python -m experiments.cale.pivot_lagtap_archive "$SOURCE" "$scratch"
  fi
  for shard in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "experiments.cale.pivot_${name}_gpu" "$dest" "$PACKED" "$SOURCE" "$scratch" "$shard"
  done
  python -m "experiments.cale.pivot_${name}_report"
  python -m "experiments.cale.pivot_${name}_view"
done
python -m experiments.cale.pivot_readstage_precision
python -m experiments.cale.pivot_readstage_compare
python -m pytest -q tests/test_cale_pivot_writebridge*.py tests/test_cale_pivot_readstage*.py
git diff --exit-code -- experiments/cale/PIVOT_WRITEBRIDGE_TABLES.md experiments/cale/PIVOT_READSTAGE_TABLES.md experiments/cale/PIVOT_READSTAGE_PRECISION.md
```

Inspect the [796 table](experiments/cale/PIVOT_WRITEBRIDGE_TABLES.md) and [801 table](experiments/cale/PIVOT_READSTAGE_TABLES.md). The first [runner](experiments/cale/pivot_writebridge_gpu.py) checks both directions at all four layers. Its [independent audit](tests/test_cale_pivot_writebridge_report.py) recalculates order averages and strict top choices. The second [runner](experiments/cale/pivot_readstage_gpu.py) evaluates subset predictions at six internal states and reruns the downstream model. Its [audit](tests/test_cale_pivot_readstage_report.py) reconstructs the score forecasts directly, including ties and extra predictions. Node.js enables an additional syntax check. Open `experiments/cale/pivot-readstage-compare.html` locally. Do not publish the trajectory files, activation arrays, private summaries or generated HTML.

The supplemental [two-row diagnostic](experiments/cale/PIVOT_READSTAGE_PRECISION.md) evaluates the A and correct-letter inner products in FP64 on exactly the same final hidden states. It changes neither upstream computation nor the primary decision rule. It cannot identify the winner over the full vocabulary.

## Filter input exchange and fixed read directions

[Filter experiment](experiments/cale/PIVOT_LAGFLOW.md) · [Last-read experiment](experiments/cale/PIVOT_READBASIS.md) · [Interactive explorer generator](experiments/cale/pivot_readbasis_compare.py)

Use the checkpoint, tokenizer, packed layers and environment from the [earlier studies](#paired-reads-and-matched-margins). The filter experiment reads the 706 source hashes and the neighbor direct report. The read experiment uses the 745 intervention and validates its 64 extraction prompts against shard 0 and the report from 781. There is no need to deposit old weights or score files in Git. Rebuild prerequisites in order. Work from this directory with absolute paths for `SOURCE`, `PACKED` and a private `OUT` directory.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for item in 786:lagflow 791:readbasis; do
  number="${item%:*}"
  name="${item#*:}"
  dest="experiments/cale/pivot-$number"
  scratch="$OUT/interventions-$number"
  mkdir "$dest" "$scratch"
  if [ "$number" = 786 ]; then
    python -m experiments.cale.pivot_lagtap_archive "$SOURCE" "$scratch"
  fi
  for job in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "experiments.cale.pivot_${name}_gpu" "$dest" "$PACKED" "$SOURCE" "$scratch" "$job"
  done
  python -m "experiments.cale.pivot_${name}_report"
  python -m "experiments.cale.pivot_${name}_view"
done
dest="experiments/cale/pivot-786-precision"
mkdir "$dest"
for job in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_lagflow_precision "$dest" "$PACKED" "$SOURCE" "$OUT/interventions-786" "$job"
done
python -m experiments.cale.pivot_lagflow_precision_report
python -m experiments.cale.pivot_readbasis_compare
python -m pytest -q tests/test_cale_pivot_lagflow*.py tests/test_cale_pivot_readbasis*.py
git diff --exit-code -- experiments/cale/PIVOT_LAGFLOW_TABLES.md experiments/cale/PIVOT_READBASIS_TABLES.md
```

The [follow-up replay](experiments/cale/pivot_lagflow_precision.py) tests BF16 rounding before SiLU with the original filter archive and identical prompts. It keeps the primary results intact. The first [runner](experiments/cale/pivot_lagflow_gpu.py) uses the original filter implementation to recompute every selected K,V row. It also computes a separate four-product estimate of that row and reports numerical error. Read [the verifier](experiments/cale/pivot_lagflow_verify.py) for the complementary-input checks. Each of the three second-study [runs](experiments/cale/pivot_readbasis_gpu.py) writes its own 16 KiB FP32 mean, with head pair 2–3 at byte offset 1024 and length 1024. Its [audit](tests/test_cale_pivot_readbasis_report.py) checks the input anchor, independent scores, decisions and paired sign tests. Install Node.js to exercise the HTML controls. Open the generated `experiments/cale/pivot-readbasis-compare.html` locally. Keep all output JSON, HTML, filter weights and activation means private. The [filter table](experiments/cale/PIVOT_LAGFLOW_TABLES.md) and [read table](experiments/cale/PIVOT_READBASIS_TABLES.md) contain only aggregates.

## Paired reads and matched margins

[Studies 781–785](experiments/cale/PIVOT_READPAIR.md) use new stems after [776–780](#filter-taps-and-final-reads). Reproduce the same Qwen4 checkpoint, environment, 706 anchor files and 745 intervention first. Run from this directory with absolute paths to the original model, packed model and a private writable folder. Use a fresh output directory. This example runs the shards sequentially.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dest=experiments/cale/pivot-781
scratch="$OUT/interventions-781"
mkdir "$dest" "$scratch"
for job in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_readpair_gpu "$dest" "$PACKED" "$SOURCE" "$scratch" "$job"
done
python -m experiments.cale.pivot_readpair_report
python -m experiments.cale.pivot_readpair_view
python -m experiments.cale.pivot_readpair_boundary
python -m pytest -q tests/test_cale_pivot_readpair*.py
git diff --exit-code -- experiments/cale/PIVOT_READPAIR_TABLES.md experiments/cale/PIVOT_READPAIR_BOUNDARY.md
```

The [runner](experiments/cale/pivot_readpair_gpu.py) writes three private 1 MiB BF16 copies of layer 38 output projection columns 256 through 511. Each shard reloads its own copy. Check that the SHA-256 digests agree. The [report](experiments/cale/pivot_readpair_report.py) tests the 16 disjoint even–odd pairs, the individual heads 2 and 3, and the 8-head block. The [audit](tests/test_cale_pivot_readpair_report.py) rechecks the original and biased readouts from the score files. Install Node.js for the additional interactive control checks. The generated HTML works offline. Keep all generated weights, per-item outputs, HTML and the full report JSON private. The [aggregate tables](experiments/cale/PIVOT_READPAIR_TABLES.md) and [exploratory threshold analysis](experiments/cale/PIVOT_READPAIR_BOUNDARY.md) contain no per-item data.

## Filter taps and final reads

[Studies 771–775](experiments/cale/PIVOT_LAGTAP.md) and [776–780](experiments/cale/PIVOT_READSPLIT.md) use two new panels after [757–770](#a-errors-and-recurrent-writes). Keep the 706 anchor files, 745 direction and 766 score shards from the preceding runs. The code verifies the frozen 766 row means against those shards. Use the same checkpoint, BF16 environment, tokenizer and prerequisites. The shards can run sequentially on one available GPU. Run from this directory with a fresh private output folder as in the preceding instructions.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for item in 771:lagtap 776:readsplit; do
  study="${item%:*}"
  name="${item#*:}"
  dest="experiments/cale/pivot-$study"
  scratch="$OUT/interventions-$study"
  mkdir "$dest" "$scratch"
  if [ "$study" = 771 ]; then
    python -m experiments.cale.pivot_lagtap_archive "$SOURCE" "$scratch"
  fi
  for job in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "experiments.cale.pivot_${name}_gpu" "$dest" "$PACKED" "$SOURCE" "$scratch" "$job"
  done
  python -m "experiments.cale.pivot_${name}_report"
done
python -m experiments.cale.pivot_readsplit_view
python -m experiments.cale.pivot_readsplit_interaction
git diff --exit-code -- experiments/cale/PIVOT_LAGTAP_TABLES.md experiments/cale/PIVOT_READSPLIT_TABLES.md experiments/cale/PIVOT_READSPLIT_INTERACTIONS.md
python -m pytest -q tests/test_cale_pivot_lagtap*.py tests/test_cale_pivot_readsplit*.py
```

The [archiver](experiments/cale/pivot_lagtap_archive.py) writes 24 KiB of private BF16 parameters, ordered by layers 36 and 38, key then value. It serializes input channels 2048–8191 at filter index 2, with little-endian bytes. Verify the SHA-256 value in the [design](experiments/cale/pivot_lagtap.py). Do not publish the slice or the generated JSON and HTML.

Compute host memory for all four residual streams. One 64 × 64 batch with 4 × 2048 BF16 coordinates per token takes 64 MiB per full state. A first implementation duplicated these across arms. Two jobs were stopped under memory pressure. Their replacements cache shared prefixes only after checking exact reconstruction. The uninterrupted job used the original layout. Neither change affects the intervention, item selection or scoring. The published runner uses the lossless layout for all jobs. Start with one job and check host memory during layers 36–39 before increasing concurrency.

The [first audit](tests/test_cale_pivot_lagtap_report.py) rebuilds scores from explicit set indices, tests 344 contrasts and recounts decisions at both ends. The [second](tests/test_cale_pivot_readsplit_report.py) checks 24,516 score contrasts plus a set-level language comparison. The [local comparison](experiments/cale/pivot-readsplit.html.in) requires both reports. Open the generated HTML after the view command. Its embedded data are the two aggregate tables.

The [four-way comparison](experiments/cale/PIVOT_READSPLIT_INTERACTIONS.md) is exploratory. It was defined after the first shard's isolated filter check. It verifies each raw file hash, separates projection along the original effect from orthogonal change, and checks all 56 decompositions against the main reports. It does not change any prespecified verdict.

## A errors and recurrent writes

[Studies 757–760](experiments/cale/PIVOT_ALPHASHIFT.md), [761–765](experiments/cale/PIVOT_SCANWRITES.md) and [766–770](experiments/cale/PIVOT_LETTERGATE.md) use three disjoint panels. Start from [745–756](#role-tokens-and-scan-history), including their prerequisites and the exported 745 mean. The same checkpoint, environment, tokenizer and BF16 operations are required. Positions and layers start at zero. Each job owns one third of each ordered 96-set block. Run from this directory on a free GPU. Use a new destination per run.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_alphashift*.py tests/test_cale_pivot_scanwrites*.py tests/test_cale_pivot_lettergate*.py
for item in 757:alphashift 761:scanwrites 766:lettergate; do
  study="${item%:*}"
  name="${item#*:}"
  dest="experiments/cale/pivot-$study"
  scratch="$OUT/route-$study"
  mkdir "$dest" "$scratch"
  for job in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "experiments.cale.pivot_${name}_gpu" "$dest" "$PACKED" "$SOURCE" "$scratch" "$job"
  done
  python -m "experiments.cale.pivot_${name}_report"
done
python -m experiments.cale.pivot_lettergate_view
git diff --exit-code -- experiments/cale/PIVOT_ALPHASHIFT_TABLES.md experiments/cale/PIVOT_SCANWRITES_TABLES.md experiments/cale/PIVOT_LETTERGATE_TABLES.md
python -m pytest -q tests/test_cale_pivot_alphashift*.py tests/test_cale_pivot_scanwrites*.py tests/test_cale_pivot_lettergate*.py
```

The [first audit](tests/test_cale_pivot_alphashift_report.py) counts unique stems with a previously correct answer lost to A. It verifies 8 paired choice tests and 756 score tests. The A-minus-reference score uses thirds of a logit to avoid rounding away exact ties. The tables express that difference in logits. The primary contrast uses the three roles where the six letters exclude A.

The [write audit](tests/test_cale_pivot_scanwrites_report.py) reorders all three shards by explicit panel indices and compares 1,968 contrasts. It enumerates all 24 permutations of each four-factor grid. The GPU procedure restores the original six fields in the actual chunked delta rule and checks the previous convolution-only splice for each unrestricted history endpoint. Include mask 3 (both K and V at 61 without either rate), its complement and the matching rotation. Input digests remain independent of this additional comparison.

The [projection audit](tests/test_cale_pivot_lettergate_report.py) checks a second paired A-loss test, 3,636 additional score contrasts, all 720 permutations, choice changes and damage to the unshifted model. Each deletion zeroes 1,024 columns in memory. The [runner](experiments/cale/pivot_lettergate_gpu.py) restores the original weight from the checkpoint in a finally block and recomputes both unmasked residuals. No checkpoint is edited on disk.

Keep the generated reader, raw trajectories, score JSON files and direction on the local machine. Only the templates, reproducible code, fixed input digests and aggregate tables belong in this branch. Tests that depend on generated artifacts run after the second invocation.

## Role tokens and scan history

[Studies 745–748](experiments/cale/PIVOT_RELAYS.md), [749–752](experiments/cale/PIVOT_SCANWAYS.md) and [753–756](experiments/cale/PIVOT_PORTAGE.md) use the same model, prefix files, source weights, tokenizer and environment as [738–744](#swapping-an-instruction-and-reusing-a-direction). Reproduce the earlier 738 shards and their directions first. Run the following in a fresh checkout with those prerequisites. All positions, layers and masks start at zero.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_relays*.py tests/test_cale_pivot_scanways*.py tests/test_cale_pivot_portage*.py
python -m experiments.cale.pivot_initials_filters "$SOURCE" "$PACKED"
for item in 745:relays 749:scanways 753:portage; do
  study="${item%:*}"
  name="${item#*:}"
  dest="experiments/cale/pivot-$study"
  scratch="$OUT/route-$study"
  mkdir "$dest" "$scratch"
  for job in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "experiments.cale.pivot_${name}_gpu" "$dest" "$PACKED" "$SOURCE" "$scratch" "$job"
  done
  python -m "experiments.cale.pivot_${name}_report"
  if [ "$study" = 745 ]; then python -m experiments.cale.pivot_relays_bundle; fi
done
python -m experiments.cale.pivot_relays_view
python -m experiments.cale.pivot_scanways_tables
python -m experiments.cale.pivot_scanways_view
python -m experiments.cale.pivot_portage_tables
git diff --exit-code -- experiments/cale/PIVOT_RELAYS_TABLES.md experiments/cale/PIVOT_SCANWAYS_TABLES.md experiments/cale/PIVOT_PORTAGE_TABLES.md
python -m pytest -q tests/test_cale_pivot_relays*.py tests/test_cale_pivot_scanways*.py tests/test_cale_pivot_portage*.py
```

For the [role experiment](experiments/cale/pivot_relays.py) every job replays the four archived rows of shard 0 at the start of each layer. The donors must retain their original vocabulary digests. All three copies of the resulting two directions must be identical. The [audit](tests/test_cale_pivot_relays_audit.py) recomputes the 3,888 sign tests and all 24 orderings from the raw scores. The [standalone loader](experiments/cale/pivot_relays_bundle.py) requires the exact 128 KiB second mean. It reads only the frozen file and the recipient residual. Its unit test checks the numerical operation on synthetic BF16 inputs. See the [tables](experiments/cale/PIVOT_RELAYS_TABLES.md). The local HTML includes aggregates only.

For the [scan experiment](experiments/cale/pivot_scanways.py) the two distinct-endpoint panels are reserved against all prior panels. Previous experiments also reserved an unused repeated-endpoint panel. That extra reservation exhausted the sampler before any model evaluation. For each of layers 34, 36 and 38 the [intervention](experiments/cale/pivot_scanways_gpu.py) crosses the final convolution row and the preceding scan separately. Both natural layer endpoints, the original filter and the complete low route are checked. The high endpoint has additional paths and serves as a comparison target. The [audit](tests/test_cale_pivot_scanways_audit.py) evaluates 3,648 tests and enumerates all 720 orderings. See the [tables](experiments/cale/PIVOT_SCANWAYS_TABLES.md).

The [transfer experiment](experiments/cale/pivot_portage.py) requires the original 745 shards, their report and the exported direction. It recomputes 1,536 previous inputs and scores 3,072 new prompts. Each single-input intervention receives just the residual, the direction and a sign. To check the archived anchors the [report](experiments/cale/pivot_portage_report.py) requires the original native vocabulary digests and 11 score fields for five conditions. The [audit](tests/test_cale_pivot_portage_report.py) realigns the shards, recounts strict wins and checks 161 contrasts. See the [transfer tables](experiments/cale/PIVOT_PORTAGE_TABLES.md). Raw-data and direction checks require the second test invocation after all files have been regenerated.

Keep input-level results, native scores, directions, HTML and generated JSON reports local. The public input files contain digests only.

## Swapping an instruction and reusing a direction

[Studies 738–744](experiments/cale/PIVOT_INITIALS.md) require the original BF16 weights, packed model, compatible tokenizer and runtime from [732–737](#routing-the-last-query-across-six-layers). Keep the verified prefix files of 706 and the original chain files and reports of 713, 720, 726 and 732. Check out a fresh copy for each replay. The [design](experiments/cale/pivot_initials.py) fixes the two prompts and 192 independent stems. The [follow-up](experiments/cale/pivot_initials_capsule.py) fixes the source of the mean and all historical recipients before analyzing the new choices.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_initials*.py
python -m experiments.cale.pivot_initials_filters "$SOURCE" "$PACKED"
for num in 738 743; do
  target="experiments/cale/pivot-$num"
  scratch="$OUT/initials-$num"
  mkdir "$target" "$scratch"
  if [ "$num" = 738 ]; then
    runner=experiments.cale.pivot_initials_gpu
  else
    python -m experiments.cale.pivot_initials_capsule
    runner=experiments.cale.pivot_initials_replay_gpu
  fi
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um "$runner" "$target" "$PACKED" "$SOURCE" "$scratch" "$j"
  done
done
python -m experiments.cale.pivot_initials_report
python -m experiments.cale.pivot_initials_replay
python -m experiments.cale.pivot_initials_view
python -m experiments.cale.pivot_initials_margins
git diff --exit-code -- experiments/cale/PIVOT_INITIALS_TABLES.md
python -m pytest -q tests/test_cale_pivot_initials*.py
node tests/test_cale_pivot_initials_view.cjs
```

The [first runner](experiments/cale/pivot_initials_gpu.py) swaps one token state or a set of positions after the only layer with a separate token input. The opposite direction supplies the complementary swap. The [validator](experiments/cale/pivot_initials_verify.py) checks directions against the measured mean projection of each group. The [independent audit](tests/test_cale_pivot_initials_audit.py) reconstructs 1,808 signed comparisons from the raw score arrays. The [historical runner](experiments/cale/pivot_initials_replay_gpu.py) verifies the original vocabulary digests and restores the full two-site change. The [secondary analysis](experiments/cale/pivot_initials_margins.py) compares the same interventions with the correct answer as a reference. The [impulse check](experiments/cale/pivot_initials_filters.py) applies the original BF16 depthwise filters in float32 to isolated unit inputs. This verifies possible connections before the gated scan only. Keep the vectors, per-input scores, manifests containing run results, and HTML local. Publish the [aggregate tables](experiments/cale/PIVOT_INITIALS_TABLES.md), code and input digests.

## Routing the last query across six layers

[Studies 732–737](experiments/cale/PIVOT_LAST_READS.md) use the same BF16 checkpoint, packed model, tokenizer, attention kernels and 706 prefix records with their direct reports as in [the single-token read](#isolating-a-single-assistant-token-read). Keep the three chain files and corresponding reports for each of 713, 720 and 726 as well. The [design](experiments/cale/pivot_last_reads.py) locks 192 fresh stems, 198 conditions and the recovery tests. Use a new destination.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_last_reads*.py
data=experiments/cale/pivot-732
save="$OUT/last-reads"
mkdir "$data" "$save"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_last_reads_gpu "$data" "$PACKED" "$SOURCE" "$save" "$j"
done
python -m experiments.cale.pivot_last_reads_report
python -m experiments.cale.pivot_last_reads_view
python -m experiments.cale.pivot_last_reads_outside
git diff --exit-code -- experiments/cale/PIVOT_LAST_READS_TABLES.md experiments/cale/PIVOT_LAST_READS_OUTSIDE.md
python -m pytest -q tests/test_cale_pivot_last_reads*.py
node tests/test_cale_pivot_last_reads_view.cjs
```

The [runner](experiments/cale/pivot_last_reads_gpu.py) preserves the evolving last state and chooses sources for positions 61 and 62 at each layer. All-open and all-closed trajectories must reproduce their actual reference passes at each layer. The weight intervention zeros a matched key and value group for all positions, then restores checkpoint rows and replays the layer. The [validator](experiments/cale/pivot_last_reads_verify.py) checks both endpoints against vocabulary scores. The [report](experiments/cale/pivot_last_reads_report.py) and [independent audit](tests/test_cale_pivot_last_reads_audit.py) check 2,152 contrasts and count strict decisions. Publish only [aggregate tables](experiments/cale/PIVOT_LAST_READS_TABLES.md) with this code. Keep the individual examples, results and interactive file local.

The [outside-letter check](experiments/cale/pivot_last_reads_outside.py) is a separate descriptive follow-up. It verifies the saved job digests and omits historical replay rows when it counts [out-of-list choices](experiments/cale/PIVOT_LAST_READS_OUTSIDE.md).

## Isolating a single assistant token read

[Studies 726–731](experiments/cale/PIVOT_SLUICE.md) follow [the position and write comparisons](#matched-attention-transfers-and-additive-replay). Keep the packed model, BF16 source checkpoint and original 706 prefix files with the corresponding direct analysis. The [registered design](experiments/cale/pivot_sluice.py) fixes the new inputs, intervention order, cross-block donors, matched weight edits and criteria. Use the same tokenizer and attention implementation. Supply a fresh destination.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_sluice*.py
data=experiments/cale/pivot-726
save="$OUT/sluice"
mkdir "$data" "$save"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_sluice_gpu "$data" "$PACKED" "$SOURCE" "$save" "$j"
done
python -m experiments.cale.pivot_sluice_report
python -m experiments.cale.pivot_sluice_view
python -m experiments.cale.pivot_sluice_axis
git diff --exit-code -- experiments/cale/PIVOT_SLUICE_TABLES.md
python -m pytest -q tests/test_cale_pivot_sluice*.py
node tests/test_cale_pivot_sluice_view.cjs
```

The [runner](experiments/cale/pivot_sluice_gpu.py) intervenes on the raw linear projections and restricts the read to one 256-channel head output. A separate weight intervention changes all positions and restores the affected rows from a fresh checkpoint copy. The [verifier](experiments/cale/pivot_sluice_verify.py) validates exact endpoints, the rank accounting and input digests. The [report](experiments/cale/pivot_sluice_report.py) groups all variants by stem. The [second implementation](tests/test_cale_pivot_sluice_audit.py) independently counts changes and tests 1,140 contrasts from the original job layout. Check the [aggregate counts](experiments/cale/PIVOT_SLUICE_TABLES.md) against the committed table. Keep individual prompts, activations, scores and the HTML viewer local.

The [separate direction check](experiments/cale/pivot_sluice_axis.py) aligns edits by wording and estimates one vector on all 96 training stems for each held-out block. Compare the constant-vector fit to the projection that uses each recipient's measured change. This additional check is descriptive and does not modify the registered tests or apply the pooled vector to the model.

## Matched attention transfers and additive replay

[Studies 720–725](experiments/cale/PIVOT_FUNNEL.md) use the checkpoint, prefix audits and all three chain files and the aggregated report from [studies 713–719](#head-complements-and-parameter-dependence). Preserve the previous working tree and the local output directories of the earlier stages. Use a fresh destination. The [registered design](experiments/cale/pivot_funnel.py) fixes 192 new six-letter sets, two sources of intervention, 139 conditions and a separate 31-condition historical replay.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_funnel*.py
data=experiments/cale/pivot-720
save="$OUT/funnel"
mkdir "$data" "$save"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_funnel_gpu "$data" "$PACKED" "$SOURCE" "$save" "$j"
done
python -m experiments.cale.pivot_funnel_report
python -m experiments.cale.pivot_funnel_view
python -m experiments.cale.pivot_funnel_tables
git diff --exit-code -- experiments/cale/PIVOT_FUNNEL_TABLES.md
python -m pytest -q tests/test_cale_pivot_funnel*.py
node tests/test_cale_pivot_funnel_view.cjs
```

The [runner](experiments/cale/pivot_funnel_gpu.py) recomputes all downstream layers after each temporary intervention. The [verifier](experiments/cale/pivot_funnel_verify.py) requires identical native vocabulary hashes and the same 11 fields for each of six shared conditions on all 1,536 historical inputs. The [analysis](experiments/cale/pivot_funnel_report.py) uses only the 6,144 new inputs in the 920 directional tests. The [independent audit](tests/test_cale_pivot_funnel_audit.py) recomputes them in raw job order. Check the regenerated [counts](experiments/cale/PIVOT_FUNNEL_TABLES.md) against the committed table. Save chain files, individual examples, scores and the offline reader locally.

## Head complements and parameter dependence

[Studies 713–719](experiments/cale/PIVOT_CROSSROADS.md) follow [the serial test](#two-serial-cuts-at-layers-35-and-38). Retain the data from studies 706–709 including both trace sets, original prefix files and direct scores. Keep the previous manifests, checkpoint, expert files and packed skeleton. The [frozen plan](experiments/cale/pivot_crossroads.py) fixes fresh six-letter sets, input order, 96 conditions and the two source swaps at layer index 34. The [factorial test](experiments/cale/pivot_crossroads_factor.py) separately compares a sum of two isolated effects to the unrestricted swap.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_crossroads*.py
data=experiments/cale/pivot-713
save="$OUT/crossroads"
mkdir "$data" "$save"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_crossroads_gpu "$data" "$PACKED" "$SOURCE" "$save" "$j"
done
python -m experiments.cale.pivot_crossroads_report
python -m experiments.cale.pivot_crossroads_sum
python -m experiments.cale.pivot_crossroads_view
python -m pytest -q tests/test_cale_pivot_crossroads*.py
node tests/test_cale_pivot_crossroads_view.cjs
```

The [runner](experiments/cale/pivot_crossroads_gpu.py) checks all 40 layers. At layer 35 it replays the original state after each temporary weight edit, and at layer 38 it clamps attention or MLP output independently at the last position. The [primary analysis](experiments/cale/pivot_crossroads_report.py) includes the native strongest non-target in both directions and counts strict reciprocal switches. The [independent audit](tests/test_cale_pivot_crossroads_audit.py) recounts these in raw job order. The [additional analysis](experiments/cale/pivot_crossroads_sum.py) evaluates fixed two-token margins, with [separate checks](tests/test_cale_pivot_crossroads_sum.py) on the fresh cohort. Keep chain files, generated scores, examples and interactive HTML local.

## Two serial cuts at layers 35 and 38

[Studies 710–712](experiments/cale/PIVOT_TRANSIT.md) test two consecutive interventions on another 192 disjoint sets. First reproduce the [paired decision study](#paired-decisions-and-inward-competitors) including its prefix manifests and the first direct report. Retain the same checkpoint, original experts and packed skeleton. The [new design](experiments/cale/pivot_transit.py) uses both unequal-end panels, covers both prompt contexts and changes neither token length nor candidate identity.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_transit*.py
data=experiments/cale/pivot-710
save="$OUT/transit"
mkdir "$data" "$save"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_transit_gpu "$data" "$PACKED" "$SOURCE" "$save" "$j"
done
python -m experiments.cale.pivot_transit_report
python -m experiments.cale.pivot_transit_view
python -m pytest -q tests/test_cale_pivot_transit*.py
node tests/test_cale_pivot_transit_view.cjs
```

The [GPU replay](experiments/cale/pivot_transit_gpu.py) compares original and joint swaps at layer 34. For the primary serial intervention, transfer only the changed layer 35 head outputs 0–7 at positions 58–62 into the original pass. Then inject only the resulting final state after layer 38 into a fresh native continuation, or clamp it to native in the first transfer. Rerun the remaining network in each branch. Preserve unhooking, permutation, expert checks, and the matched bank, token and layer controls. The [report](experiments/cale/pivot_transit_report.py) checks each predeclared comparison in each context and margin. The [audit](tests/test_cale_pivot_transit_audit.py) independently recomputes the signs and paired reversals. These are next-token scores. Keep the private chain files, local JSON and generated HTML offline.

## Paired decisions and inward competitors

[Studies 706–709](experiments/cale/PIVOT_NEIGHBOR.md) start from 192 new six-letter sets. Fix the same checkpoint and tokenizer as in [paired head interventions](#paired-head-interventions). Use the original experts, a packed skeleton, private workspace `OUT` and the sealed 638 ranking. Keep the earlier prefix manifests, scores and selection files used to verify it. Allow at least 12 GiB of free disk for both sets of private input states. The commands below run one shard at a time in Bash. Each shard needs a single free device with at least 13.25 GiB available at load. To run the three shards concurrently, assign each its own GPU and wait for all three before starting the next stage. Keep job numbers 0, 1 and 2.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_neighbor*.py
for n in 706 707; do
  data="experiments/cale/pivot-$n"
  save="$OUT/neighbor-$n"
  mkdir "$data" "$save"
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_neighbor_prefix "$data" "$PACKED" "$SOURCE" "$save" "$j"
  done
done
python -m experiments.cale.pivot_neighbor_report 0 1
python -m pytest -q tests/test_cale_pivot_neighbor_audit.py
for n in 706 707; do
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_neighbor_gpu "experiments/cale/pivot-$n" "$PACKED" "$SOURCE" "$OUT/neighbor-$n" "$j"
  done
done
python -m experiments.cale.pivot_neighbor_report
python -m experiments.cale.pivot_neighbor_rivals
python -m experiments.cale.pivot_neighbor_outside
python -m pytest -q tests/test_cale_pivot_neighbor*.py
python -m experiments.cale.pivot_neighbor_view
node tests/test_cale_pivot_neighbor_view.cjs
```

The [plan](experiments/cale/pivot_neighbor.py) defines 7 unrestricted arms and 21 pairs of interventions on a joint 58+61 swap at the input to layer 34. Inspect the [prefix](experiments/cale/pivot_neighbor_prefix.py) and [suffix](experiments/cale/pivot_neighbor_gpu.py) separately. The [verifier](experiments/cale/pivot_neighbor_verify.py) checks model and token hashes, top-two identities against fixed competitors, exact native and joint score replay, two boundary identities, and expert audits. [Aggregation](experiments/cale/pivot_neighbor_report.py) pairs each stem across position, cue and wording, with [independent recounts](tests/test_cale_pivot_neighbor_audit.py) from the raw scores. A paired reversal can include a tied failure. Exact exchanges require unique winners and the two original IDs in opposite order. These are next-token interventions, with no sampling or answer-length cutoff. Keep private inputs, scores and rendered examples offline.

After observing one first-context exchange against a fourth-position letter, we added a separate [exploratory readout](experiments/cale/pivot_neighbor_rivals.py). It records the six list scores and the strongest original non-target from each wording on the same vocabulary vectors. Each original rival stays fixed across both wordings. This does not change the intervention schedule or pass rules. The dynamic maximum over all non-targets is reported separately. Cases where the wrong model tied are marked because the particular tied token can depend on top-k ordering. The [out-of-list audit](experiments/cale/pivot_neighbor_outside.py) uses the local `pivot-waypoint.json` and its prefix scores from [702–705](#paired-residual-transfers-through-head-seven) together with both direct reports. It was added after inspecting the two backgrounds. Count only unique errors as out-of-list.

## Paired residual transfers through head seven

[Studies 702–705](experiments/cale/PIVOT_WAYPOINT.md) test the two background instructions from 698 on another 192 sets. The [plan](experiments/cale/pivot_waypoint.py) lists all seven layer inputs, four position groups, two transfer directions, fixed 2nd-place tokens and 206,928 directional decisions. Use the [paired head setup](#paired-head-interventions) for `SOURCE`, `PACKED` and a private directory `OUT`. Run Bash at the lab root. Retain the original experts, the previous selection and its score manifests. Reserve about 60 GiB for the private operands and outputs across both backgrounds. Three simultaneous jobs require three separate devices and substantial host RAM. For one device, execute the same logical jobs serially with IDs 0, 1 and 2.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_waypoint*.py
run_waypoint_jobs() {
  local stage=$1 j pid pids="" rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_waypoint_$stage" "$data" "$PACKED" "$SOURCE" "$save" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
for stage in prefix gpu; do
  for num in 702 703; do
    data="experiments/cale/pivot-$num"
    save="$OUT/waypoint-$num"
    if [ "$stage" = prefix ]; then mkdir "$data" "$save"; fi
    run_waypoint_jobs "$stage"
  done
  if [ "$stage" = prefix ]; then python -m experiments.cale.pivot_waypoint_data 0 1; fi
done
python -m experiments.cale.pivot_waypoint_report
python -m experiments.cale.pivot_waypoint_pairs
python -m experiments.cale.pivot_waypoint_view
python -m pytest -q tests/test_cale_pivot_waypoint*.py
node tests/test_cale_pivot_waypoint_view.cjs
```

The [first pass](experiments/cale/pivot_waypoint_prefix.py) reruns all downstream layers for each residual intervention and records the unrestricted vocabulary scores. Inputs are identical except for token 18 between wordings or token 23 between cues. After the layer-1 PLE input, exchanging the selected sites in the reverse run constructs the complementary residual. Check the original, opposite runtime arguments, batch rotation, unhooking, all unchanged earlier positions and [expert arithmetic](experiments/cale/pivot_waypoint_grid.py). Keep BF16 tile batches at 128 including the tail. Short batches produced arithmetic differences in a preliminary kernel check. Each layer checks a full 4,096-token reference and a rotating 64-token sample on every other call.

The [second pass](experiments/cale/pivot_waypoint_gpu.py) reads 106 factor combinations and nine cue conditions per input. It recomputes head 7 with the recipient indexer, then applies the original projection to the recipient heads. The 35–39 MLPs evaluate final positions in tiles and check a whole isolated forward pass per tile. The [reader](experiments/cale/pivot_waypoint_data.py) verifies the raw prompt and file digests, competitors, native scores and inverse transfers. The [independent check](tests/test_cale_pivot_waypoint_audit.py) reassembles the live score grids and recomputes the planned contrasts and sign counts. The [post hoc pair analysis](experiments/cale/pivot_waypoint_pairs.py) counts simultaneous reversals of both original decisions. It was added after seeing the first background in the unrestricted run. It does not change any gates. Keep generated arrays and the interactive `experiments/cale/pivot-waypoint.html` offline.

## Reciprocal single-token transfers

[Studies 698–701](experiments/cale/PIVOT_DICTION.md) use 192 new letter sets to isolate token 18 in two backgrounds. Study directories 698 and 699 store data for the first and second background. Both provide inputs to the [factor and rank analyses](experiments/cale/pivot_diction_report.py) of 700 and 701. [The design](experiments/cale/pivot_diction.py) locks trial order, references, all 285 states and 263,520 one-sided decisions across both directions. Each of three job IDs processes the same 32 out of 96 sets in each block for both wordings, both questions and both placements. Use the [paired head setup](#paired-head-interventions) for `SOURCE`, `PACKED` and a private directory `OUT`. Run Bash from this lab root. Reserve about 5 GiB per background for captures plus room for replay and outputs. Keep generated files private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_diction*.py
run_diction_jobs() {
  local stage=$1 j pid pids="" rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_diction_$stage" "$data" "$PACKED" "$SOURCE" "$save" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
for stage in prefix gpu; do
  for num in 698 699; do
    data="experiments/cale/pivot-$num"
    save="$OUT/diction-$num"
    if [ "$stage" = prefix ]; then mkdir "$data" "$save"; fi
    run_diction_jobs "$stage"
  done
done
python -m experiments.cale.pivot_diction_report
python -m experiments.cale.pivot_diction_view
python -m experiments.cale.pivot_diction_runners
python -m pytest -q tests/test_cale_pivot_diction*.py
node tests/test_cale_pivot_diction_view.cjs
```

The three parallel processes need separate devices and ample host memory. To run one device, process the three logical jobs serially on that device, keeping their original IDs. Finish all captures before replay. The [prefix observer](experiments/cale/pivot_diction_prefix.py) records only counts and sums of squares for selected positions at layers 0 through 35. [Wording edits](experiments/cale/pivot_diction_gpu.py) exchange factors before [attention replay](experiments/cale/pivot_fjord_attention.py), then apply only the post-gate output of head 7 at the final position. [Verification](experiments/cale/pivot_diction_verify.py) checks the original runners and complementary wordings. [The independent audit](tests/test_cale_pivot_diction_audit.py) reconstructs position contrasts, recomputes contributions from all 24 orders, and checks signs and individual recoveries. The [post hoc analysis](experiments/cale/pivot_diction_runners.py) partitions original paired wins by identity of the second-place token. It bootstraps the paired sums and their denominators jointly, and checks cancellation of common logit changes. It contributes no new decision gates. Inspect the results in `experiments/cale/pivot-diction.html` without a network connection.

## Reciprocal wording interventions

[Studies 694–697](experiments/cale/PIVOT_PHRASING.md) use the same 192 new six-letter list sets for all sixteen prompts. The [design](experiments/cale/pivot_phrasing.py) partitions the prompts into four shards. Each shard contains both independent blocks of 96 sets. The three logical jobs split each block into groups of 32 sets, each evaluated in two orders. Never pool repeated prompts as independent sets.

Use the private model, packed checkpoint, tokenizer and selection from [the paired head runs](#paired-head-interventions). From the circuit library root, set `SOURCE`, `PACKED` and the private scratch root `OUT` as described there. Reserve scratch space for all four stages of prefix capture (about 10 GiB per shard for these inputs), replay and temporary files. Keep captures, raw scores and generated reports private. The commands below use Bash and three GPUs. On one device, run each stage's three job IDs in sequence on the same GPU. Retain the original batches and job numbering.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_phrasing*.py
run_phrasing_jobs() {
  local stage=$1 j pid pids="" rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_phrasing_$stage" "$data" "$PACKED" "$SOURCE" "$save" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
for stage in prefix gpu; do
  for num in 694 695 696 697; do
    data="experiments/cale/pivot-$num"
    save="$OUT/phrasing-$num"
    if [ "$stage" = prefix ]; then mkdir "$data" "$save"; fi
    run_phrasing_jobs "$stage"
  done
done
python -m experiments.cale.pivot_phrasing_report
python -m experiments.cale.pivot_phrasing_view
python -m pytest -q tests/test_cale_pivot_phrasing*.py
node tests/test_cale_pivot_phrasing_view.cjs
```

The [verifier](experiments/cale/pivot_phrasing_verify.py) checks the twelve batches of token sequences by digest, baseline replays, head readout and shared factors. [Interventions](experiments/cale/pivot_phrasing_gpu.py) separate the full change in the head's interaction from a projection onto 25 uppercase directions. The [report](experiments/cale/pivot_phrasing_report.py) uses a conditional average over two removal orders for M and D, holding question and layout components present. [The independent audit](tests/test_cale_pivot_phrasing_audit.py) recounts all 135,144 one-sided tests and checks individual rescues. [The letter readout](experiments/cale/pivot_phrasing_code.py) counts each set once per wording. Inspect `experiments/cale/pivot-phrasing.html` offline. In this view each lexical contrast points toward the second wording even when the edit starts from that wording. The case explorer lists original strict wins lost under a QKV swap, a sign flip or joint value restoration. Its token breakdown is descriptive and never affects the prespecified tests.

## Cross-list letter transfer

[Studies 688–693](experiments/cale/PIVOT_GRAFT.md) move the question-by-order interaction of head 7 into prompts with different middle letters. The [frozen plan](experiments/cale/pivot_graft.py) reserves 192 disjoint bundles with three receiver and four donor panels. Use the same private model, packed checkpoint, tokenizer and measured selection from [the paired head runs](#paired-head-interventions). Use Bash from the circuit library root. Set `SOURCE`, `PACKED` and a private scratch directory `OUT` as in those instructions. Allocate about 6 GiB of scratch space per logical job. Keep all generated files private.

The three job IDs partition the same 96 lists in each block. Each input batch has 64 prompts for 32 lists in both orders. To use one device, run the three commands within each stage sequentially on that device, retaining all job IDs. Only start the second stage when the entire first stage has finished.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
data=experiments/cale/pivot-688
save="$OUT/graft-private"
python -m pytest -q tests/test_cale_pivot_graft*.py
mkdir "$data" "$save"
run_graft_jobs() {
  local stage=$1 j pid pids="" rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_graft_$stage" "$data" "$PACKED" "$SOURCE" "$save" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_graft_jobs prefix
run_graft_jobs gpu
python -m experiments.cale.pivot_graft_report
python -m experiments.cale.pivot_graft_view
python -m pytest -q tests/test_cale_pivot_graft*.py
node tests/test_cale_pivot_graft_view.cjs
```

[Replay](experiments/cale/pivot_graft_gpu.py) uses the same frozen output columns for every recipient and donor. The extra logits always score the absent letters on the original recipient. Read the [verifier](experiments/cale/pivot_graft_verify.py), [decision rules](experiments/cale/pivot_graft_report.py) and [independent audit](tests/test_cale_pivot_graft_audit.py) together. The audit follows every strict win, checks 8,448 directional tests and recomputes contributions in all 24 removal orders. Open `experiments/cale/pivot-graft.html` offline to inspect 4,608 recipient prompts under both suffixes, including ties and loss recovery. The absent-letter score contrast is separate from the generated top token.

## Paired head interventions

[Studies 673–681](experiments/cale/PIVOT_CONCORD.md) test the overlapping uppercase directions of layer 35 heads 7 and 6 on a new cohort. [Studies 682–687](experiments/cale/PIVOT_PARITY.md) intervene on the interaction of question and layout in a second, disjoint cohort. Use the same model, tokenizer, packed copy, precision and CUDA environment as [664–672](#joint-newline-interventions) and preserve the measured files required by [638–642](#layer-35-head-groups-and-projection-weights). Save each study's prefix tensors and repair packs in its own private directory. The previous study's generated reports are optional for these runs. Keep all run artifacts out of the public repository.

Run these two stages in Bash from the circuit library root. Set `SOURCE`, `PACKED` and an existing private `OUT` directory. The following example uses three available devices. If using one device, use that device for each job sequentially. Keep the logical job numbers and do not start a replay before all three prefix jobs have finished. Allow about 5 GiB of scratch storage for each logical job and headroom for CPU offload.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run_head_jobs() {
  local stage=$1 j pid pids="" rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_${study}_$stage" "$data" "$PACKED" "$SOURCE" "$save" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
study=concord
data=experiments/cale/pivot-673
save="$OUT/concord-private"
python -m pytest -q tests/test_cale_pivot_concord*.py
mkdir "$data" "$save"
run_head_jobs prefix
run_head_jobs gpu
python -m experiments.cale.pivot_concord_capture "$SOURCE" "$save"
python -m experiments.cale.pivot_concord_report
python -m experiments.cale.pivot_concord_decode
python -m pytest -q tests/test_cale_pivot_concord*.py
```

The [frozen comparisons](experiments/cale/pivot_concord.py) distinguish fixed BF16 operators, edited head activations and matched output displacements. The [operator checks](experiments/cale/pivot_concord_weights.py) verify exact repairs for both heads. The [score audit](tests/test_cale_pivot_concord_audit.py) reconstructs 29,184 one-sided tests, grouped intervals and answer transitions directly. The [natural capture](experiments/cale/pivot_concord_capture.py) uses the saved intervention bases after checking their projectors. The [decoding plan](experiments/cale/pivot_concord_coding.py) is conditional on the first cohort, which motivated the fresh test below.

## Layout and question interaction

Use the same shell and job function. The [independent plan](experiments/cale/pivot_parity.py) reserves another 192 lists. For each input, separate the contributions of the question, endpoint order, and their interaction. The [intervention code](experiments/cale/pivot_parity_gpu.py) checks exact recombination of the four natural corners, transfers the interaction from the other wording, and restricts edits to the selected head outputs at the final token. The [audit](tests/test_cale_pivot_parity_audit.py) recomputes 13,824 one-sided tests and checks answer loss, rescue and new errors on the same prompts. A [descriptive audit](experiments/cale/pivot_parity_losses.py) partitions lost strict wins into wins by the designated rival or another token and two kinds of ties. It also tracks the original runner-up and the original top-two margin within one logit. These post hoc counts do not alter the registered decisions.

```sh
study=parity
data=experiments/cale/pivot-682
save="$OUT/parity-private"
python -m pytest -q tests/test_cale_pivot_parity*.py
mkdir "$data" "$save"
run_head_jobs prefix
run_head_jobs gpu
python -m experiments.cale.pivot_parity_report
python -m experiments.cale.pivot_parity_losses
python -m pytest -q tests/test_cale_pivot_parity*.py
python -m experiments.cale.pivot_concord_view
python -m pytest -q tests/test_cale_pivot_concord_view.py
node tests/test_cale_pivot_concord_view.cjs
```

Open `experiments/cale/pivot-concord.html` offline. The first two sections use the first cohort. The last section uses only the independent intervention cohort. The selectors change the panel, head group, and suffix. Changing the wording or the example list only changes the four natural prompts displayed. A correct four-input decoding result alone does not establish that the model needs that component to produce a single answer.

## Joint newline interventions

[Studies 664–669](experiments/cale/PIVOT_NEWLINE.md) test the candidate from [658–663](#nested-token-interventions) on 192 new stems. Keep the same CUDA environment, model, packed copy, tokenizer, all earlier input fingerprints, and measured artifacts from [638–642](#layer-35-head-groups-and-projection-weights). Set `OUT` to a private scratch directory. Each logical job needs 5 GiB of scratch space and about 30 GiB of available host RAM. The commands below use three available devices. On one device, execute the three job IDs sequentially within each stage. Preserve the job IDs and order.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_newline*.py
dest=experiments/cale
data=$dest/pivot-664
private_dir="$OUT/newline-private"
mkdir "$data" "$private_dir"
run_newline_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_newline_$stage" "$data" "$PACKED" "$SOURCE" "$private_dir" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_newline_stage prefix
run_newline_stage gpu
python -m experiments.cale.pivot_newline_report
python -m experiments.cale.pivot_newline_view
python -m experiments.cale.pivot_newline_overlap
python -m experiments.cale.pivot_newline_templates "$PACKED"
python -m pytest -q tests/test_cale_pivot_newline*.py
node tests/test_cale_pivot_newline_view.cjs
```

The [plan](experiments/cale/pivot_newline.py) fixes the two late newline positions, two earlier copies, the adjacent tokens and both singleton comparisons. The [GPU replay](experiments/cale/pivot_newline_gpu.py) checks each pair and its complement against independently written tensors in both directions. Compare head 7 with head 6. Preserve the recipient gate for localization. Evaluate the same 16 conditions per panel with native and fixed layer 35 MLP writes. The live suffix is primary.

The [analysis](experiments/cale/pivot_newline_report.py) checks whether the two late sites exceed half of the full interaction and both matched controls for insertion and restoration. Test the narrower claim of beating each singleton separately. For wording comparisons first align both frames and questions by block, stem and placement. Reuse a stem's bootstrap index across all its variants. The [independent audit](tests/test_cale_pivot_newline_audit.py) reconstructs the 115,200 individual and 960 paired directional tests, the uncertainty intervals and answer transitions. The [post hoc overlap audit](experiments/cale/pivot_newline_overlap.py) compares the actual win masks after restoring either or both values. With `--operators` it follows the same recovered items under all readout edits. The [wording audit](experiments/cale/pivot_newline_templates.py) checks token alignment of all simple substitutions between the two source frames using one sentinel list. It performs no model inference. Keep the private directory and all original artifacts for the parameter replay.

## Uppercase output weights

[Studies 670–672](experiments/cale/PIVOT_ALPHABET.md) reuse all 4,608 inputs and saved states from study 664. Run after [664–669](#joint-newline-interventions) in the same Bash session. Keep the original 664 trace files for exact score comparisons.

```sh
python -m pytest -q tests/test_cale_pivot_alphabet*.py
data="$dest/pivot-670"
mkdir "$data"
cp "$dest"/pivot-664/prefix-[012].json "$data"/
run_alphabet() {
  local pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_alphabet_gpu "$data" "$PACKED" "$SOURCE" "$private_dir" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_alphabet
python -m experiments.cale.pivot_alphabet_report
python -m experiments.cale.pivot_alphabet_view
python -m experiments.cale.pivot_newline_overlap --operators
python -m pytest -q tests/test_cale_pivot_alphabet*.py
node tests/test_cale_pivot_alphabet_view.cjs
```

The [operators](experiments/cale/pivot_alphabet_weights.py) use 25 directions defined by uppercase vocabulary differences and the output weight columns of head 7. Compare removal and retention to equal-dimensional controls, including a matched weight change. Rebuild the original operator using separately stored columns. The [replay](experiments/cale/pivot_alphabet_gpu.py) applies each BF16 operator at the last position and runs both suffixes. The [verifier](experiments/cale/pivot_alphabet_verify.py) requires all 16 restored corners to equal the original final scores for every item, and checks that the original vocabulary output digest is unchanged. The [report](experiments/cale/pivot_alphabet_report.py) keeps the direct readout geometry separate from evidence of an effect on the final answers. Keep all private tensors, operator packs, traces, local reports and generated HTML out of Git. Only input fingerprints, procedures, source and aggregate findings belong in the public branch.

## Nested token interventions

[Studies 658–663](experiments/cale/PIVOT_LITTORAL.md) test the next localization step after [653–657](#token-level-key-and-value-replay). Retain the measured selection, raw inputs and aggregate from [638–642](#layer-35-head-groups-and-projection-weights) and the preceding input plans. Use the same Bash environment with Python, Node.js, the original checkpoint, packed copy and tokenizer. The three workers need at least 5 GiB of scratch space each plus space for scores. Allow about 30 GiB of available host RAM per concurrent worker. Run the workers sequentially on a single device if necessary, with their original job numbers and order preserved.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_littoral*.py
dest=experiments/cale
data=$dest/pivot-658
private_dir="$OUT/littoral-private"
mkdir "$data" "$private_dir"
run_littoral_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_littoral_$stage" "$data" "$PACKED" "$SOURCE" "$private_dir" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_littoral_stage prefix
run_littoral_stage gpu
python -m experiments.cale.pivot_littoral_report
run_littoral_stage probe
python -m experiments.cale.pivot_littoral_screen
python - "$PACKED" <<'PY'
import sys
from pathlib import Path
from experiments.cale import preflight, pivot_littoral_lines
pivot_littoral_lines.verify_tokens(preflight.check_tokenizer(Path(sys.argv[1])))
PY
python -m experiments.cale.pivot_littoral_lines
python -m experiments.cale.pivot_littoral_view
python -m pytest -q tests/test_cale_pivot_littoral*.py
node tests/test_cale_pivot_littoral_view.cjs
```

The [frozen design](experiments/cale/pivot_littoral.py) reserves 192 new stems. The 34 sites come from removing 23 earlier positions from the previous 57. The [GPU replay](experiments/cale/pivot_littoral_gpu.py) verifies equal inputs and exact K and V splices in both directions and complements. It separately replaces each block of 256 KV coordinates to check which group affects heads 6 and 7. Leave the recipient indexer unchanged. Repeat all 228 corners per head, using a common unmodified arm, and run both complete suffixes. The [verifier](experiments/cale/pivot_littoral_verify.py) checks trace identities, the original answer candidates and coverage.

The [report](experiments/cale/pivot_littoral_report.py) reuses the prior J interaction. At the original gate compare insertion at S and total minus insertion at the complement. For K use J(S,all), for V use J(all,S), and for joint edits use J(S,S). Apply all registered contrast directions. Border dominance requires successful parent and site tests, exceeding half the parent, and beating both other regions, for both insertion and restoration. Tail localization also requires all three matched pairs, then position 63 must beat position 62. The [independent calculation](tests/test_cale_pivot_littoral_audit.py) reads the original scores in stem order and checks all 147,456 one-sided tails, paired intervals and same-item outcomes.

[Study 663](experiments/cale/pivot_littoral_basis.py) is exploratory. Keep the exact saved states, query rows and measured traces from the main run. The [readout probe](experiments/cale/pivot_littoral_probe.py) writes distinct basis vectors into each value position to recover attention probabilities at each Q,K setting. It repeats the identity with a channel permutation and checks unused coordinates. For each position multiply the Q-by-K difference of these weights by the original projected V difference on the same example. Average only after multiplication. The [screen](experiments/cale/pivot_littoral_screen.py) checks 110 registered key/value combinations, the native anchors, the two overlapping singleton edits and direct value edits at positions 23–63. Shift the attention pattern through all 95 other lists within a condition to check item alignment. Rank by the lower mean across insertion and restoration on the first BX/XB block alone. Transfer the position unchanged to all other blocks and panels. The screen measures two local projections. It does not estimate final logits.

The [same-token comparison](experiments/cale/pivot_littoral_lines.py) is post hoc. Sum two observed single-site V effects per item and compare that prediction with the full local interaction for head 7 after gating. Contrast the late newlines (58, 61) with earlier copies (34, 38) and adjacent markers (59, 60). These sums are predictions. Testing simultaneous two-site interventions requires fresh data.

Keep prefix tensors, score files, probe arrays, generated JSON and the [offline reader](experiments/cale/pivot_littoral_view.py) output local. The public tests use analytic controls and skip measurement-dependent checks when the corresponding artifacts are absent.

## Token-level key and value replay

[Studies 653–657](experiments/cale/PIVOT_STRAIT.md) test the exploratory interaction from [648–652](#four-factor-attention-replay) on reserved lists. Keep the measured selection, raw inputs and aggregate from [638–642](#layer-35-head-groups-and-projection-weights), as well as all preceding plan files. Use the same Bash environment, source, pack, tokenizer and three logical workers. Each processes 24 batches of 64. Allocate fresh directories, at least 5 GiB per worker for private prefix states, and host memory for two sets of 303 last-token states per batch. Preserve the input and worker order.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_strait*.py
dest=experiments/cale
data=$dest/pivot-653
mkdir "$data"
OO="$OUT/strait-private"
mkdir "$OO"
run_strait_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_strait_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_strait_stage prefix
run_strait_stage gpu
python -m experiments.cale.pivot_strait_report
python -m experiments.cale.pivot_strait_view
python -m experiments.cale.pivot_strait_partition > "$dest/pivot-strait-partition.json"
python -m experiments.cale.pivot_strait_chain > "$dest/pivot-strait-chain.json"
python -m pytest -q tests/test_cale_pivot_strait*.py
node tests/test_cale_pivot_strait_view.cjs
```

Inspect the [sealed grid](experiments/cale/pivot_strait.py) and [prefix adapter](experiments/cale/pivot_strait_prefix.py). Both questions share a 64-token sequence except at position 23. Partition K and V before head grouping into that position, endpoints 40 and 55, interior letters 43, 46, 49 and 52, and the complement. Compare the inner pair and the two tokens immediately following the endpoints as separate size controls. Replay each group alone and restore it by taking all other positions from the opposite question. Measure each of the 16 K by V group pairs too. Keep the original indexer and insert a single post-gate head. Heads 7 and 6 share K and V. Their score contributions need not be independent.

The [replay](experiments/cale/pivot_strait_gpu.py) checks that a unit-gate read multiplied by the native sigmoid exactly recovers each ordinary post-gate observation. For local diagnostics project each side onto the selected output columns and the same target-minus-rival unembedding difference. These linear measurements omit later transformations. Only the two suffix replays measure the final vocabulary. Check both the unmodified and all-swapped corners. Require the [input identities](experiments/cale/pivot_strait_verify.py), worker permutation, prefix checks and undo.

At each fixed gate and key setting, subtract the separate Q and V drops from their joint gap drop. Test how that interaction changes with K. The [report](experiments/cale/pivot_strait_report.py) checks both signs of 52 contrasts per condition, head and readout. The [independent audit](tests/test_cale_pivot_strait_report.py) expands eight corners directly from the original scores, checks all 39,936 tails and recomputes paired intervals. The [synthetic fixture](tests/test_cale_pivot_strait_synthetic.py) checks item order before resampling. The [reader](experiments/cale/pivot_strait_view.py) separates observed flips, comparisons, losses and exact restorations. Keep raw logits, traces, model data and generated output files local.

The [partition diagnostic](experiments/cale/pivot_strait_partition.py) is descriptive. It was added before reading the new measurements and is separate from the registered tests. For each item subtract the sum of four disjoint site effects from the entire effect. Divide mean absolute error by the mean absolute entire effect only when the latter is nonzero. Report pre-gate, post-gate and both final readouts separately. The groups must never be treated as four independent samples.

The [paired audit](experiments/cale/pivot_strait_chain.py) is post hoc. Align the worker, row and placement of each example across stages and compare the counts with each original condition. For a restricted site S, test the signs of I(none,S) and I(S,S) with the recipient gate. Report whether the complementary sites also reverse. These counts do not test accuracy or causal mediation.

After scoring, use this optional CPU check to distinguish unchanged positions from candidates in the complement. It verifies the saved state hashes and compares BF16 bits at the input to layer 35. A changed vector does not prove a change in its projected key, value or attention weight.

```sh
CUDA_VISIBLE_DEVICES='' python - "$PACKED" "$OO" <<'PY'
from pathlib import Path
import json, sys, torch
from experiments.cale import pivot_strait as p, pivot_strait_verify as v
from experiments.cale import pivot_tributary_prefix as pre, preflight

tok = preflight.check_tokenizer(Path(sys.argv[1]))
folder = Path(sys.argv[2])
_, info = v.load()
changed = torch.zeros(64, dtype=torch.int64)
for job in range(3):
    name = f"prefix-{job}.json"
    raw = (p.ROOT / "pivot-653" / name).read_bytes()
    assert v.shared.sha(raw) == info["hashes"][name]
    seals = json.loads(raw)["rows"]
    assert len(seals) == p.CELLS == 24
    for n in range(0, p.CELLS, 2):
        x, y = [pre.restore(folder, job, i, seals[i])["x"] for i in (n, n+1)]
        changed += (x.view(torch.int16) != y.view(torch.int16)).any(-1).sum(0)
print("Pairs with a changed vector at each position", changed.tolist())
print("Remaining sites", [i for i in p.SUBSETS["rest"] if changed[i]])
task = p.caraway.prompts.prev.prev.prev.p.task.encode
for frame in p.FRAMES:
    seq = task(tok, "ABCDEF", ((frame, ("first", "last")),))[0]
    print(tok.decode(seq[23:40]), tok.decode(seq[56:]))
PY
```

## Four-factor attention replay

[Studies 648–652](experiments/cale/PIVOT_FJORD.md) exclude every recipient and donor list from [643–647](#centered-head-transfer). They use its list generator and the ranking and measured inputs from [638–642](#layer-35-head-groups-and-projection-weights). Use the same environment, keep the sealed selection, and create fresh data and private directories. Each worker processes 24 batches.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_fjord*.py
dest=experiments/cale
data=$dest/pivot-648
mkdir "$data"
OO="$OUT/fjord-private"
mkdir "$OO"
run_fjord_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_fjord_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_fjord_stage prefix
run_fjord_stage gpu
python -m experiments.cale.pivot_fjord_report
python -m experiments.cale.pivot_fjord_view
python -m experiments.cale.pivot_fjord_interaction
python -m pytest -q tests/test_cale_pivot_fjord*.py
node tests/test_cale_pivot_fjord_view.cjs
```

Follow the [plan](experiments/cale/pivot_fjord.py) and [prefix](experiments/cale/pivot_fjord_prefix.py). For a pair of questions about one list, [replay](experiments/cale/pivot_fjord_attention.py) every combination of the last raw query and gate logit, and all 64 keys and values. Require exact reproduction of the unmodified head and the paired head at the two natural corners. Only one post-gate head enters the recipient. Repeat for head 6. Check the Q and gate row knockouts separately and restore them from disk.

The [controls](experiments/cale/pivot_fjord_bridge.py) test the sibling at measured and matching lengths, two signs of rotation within streams and two across streams. Compare the two [MLP settings](experiments/cale/pivot_fjord_gpu.py) separately. The [verification](experiments/cale/pivot_fjord_verify.py) and [paired report](experiments/cale/pivot_fjord_report.py) check the endpoints, geometry, strict answer transitions and signed effects. The [offline viewer](experiments/cale/pivot_fjord_view.py) shows all corners. An average over 24 insertion orders is descriptive. The primary test requires insertion, restoration and whole-head effects above controls in every eligible condition with no missing cells. Keep raw scores, model data and generated reports local.

The [interaction diagnostic](experiments/cale/pivot_fjord_interaction.py) was added after reading the results. At fixed G and K, subtract the separate Q and V changes from the joint change relative to that same anchor. Count negative-to-positive transitions as K changes. The program prints both individual counts out of 1,536 and condition means crossing zero out of 16. Panels 0, 1 and 2 are BX/XB, BB/XX and XY/YX. This comparison has no effect on the registered decisions.

## Centered head transfer

[Studies 643–647](experiments/cale/PIVOT_ESTUARY.md) use the sealed selection from [638–642](#layer-35-head-groups-and-projection-weights). Keep the previous data and summary. Run three workers with the same Bash environment and model. Each worker processes 24 recipient batches and 32 donor batches. Use new directories.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_estuary*.py
dest=experiments/cale
data=$dest/pivot-643
mkdir "$data"
OO="$OUT/estuary-private"
mkdir "$OO"
run_estuary_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_estuary_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_estuary_stage prefix
run_estuary_stage gpu
python -m experiments.cale.pivot_estuary_report
python -m experiments.cale.pivot_estuary_view
python -m pytest -q tests/test_cale_pivot_estuary*.py
node tests/test_cale_pivot_estuary_view.cjs
```

Check the [plan](experiments/cale/pivot_estuary.py) and [prefix](experiments/cale/pivot_estuary_prefix.py). Split head 7 into a midpoint and a signed half-difference across the two questions on one list. Test removal, reversal, projection masking, exact weight restoration and return of head 7 in a full swap. The [transfer](experiments/cale/pivot_estuary_bridge.py) replaces all four interior letters while keeping, reversing or changing the endpoints. Evaluate positive and negative matched perturbations at the receiver midpoint. Carry the same design through both [MLP settings](experiments/cale/pivot_estuary_gpu.py).

The [verification](experiments/cale/pivot_estuary_verify.py) checks alignment, controls and original scores. The [report](experiments/cale/pivot_estuary_report.py) keeps every cell and reports signed tests and same-item recovery separately. The [viewer](experiments/cale/pivot_estuary_view.py) is offline. Do not interpret a switch of identical endpoints as a test of order. Keep traces, weights and generated artifacts local.

## Layer 35 head groups and projection weights

[Studies 638–642](experiments/cale/PIVOT_TRIBUTARY.md) start from [632–637](#value-gain-and-head-transport). Keep that summary and all six prior JSON files. The same three logical workers use fresh private directories for 52 batches each, including the 4 held out for selection. Allow space for the saved BF16 inputs and private projection blocks. Use the same model, tokenizer, worker order and Bash environment. The [synthetic test](tests/test_cale_pivot_tributary_synthetic.py) checks the paired analysis without weights.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_tributary*.py
dest=experiments/cale
data=$dest/pivot-638
mkdir "$data"
OO="$OUT/tributary-private"
mkdir "$OO"
run_tributary_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_tributary_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_tributary_stage prefix
CUDA_VISIBLE_DEVICES="" python -m experiments.cale.pivot_tributary_rank
run_tributary_stage gpu
python -m experiments.cale.pivot_tributary_report
python -m experiments.cale.pivot_tributary_view
python -m pytest -q tests/test_cale_pivot_tributary*.py
node tests/test_cale_pivot_tributary_view.cjs
```

Follow the [design](experiments/cale/pivot_tributary.py) and [prefix checks](experiments/cale/pivot_tributary_prefix.py). Rank 16 post-gate head contributions by their worst signed alignment across four discovery panels on the last 96 stems. Seal the [selection](experiments/cale/pivot_tributary_rank.py) once before evaluating the other 192 stems. Compare the first head to the second and the first four to ranks 5–8. The [interventions](experiments/cale/pivot_tributary_bridge.py) swap selected inputs, restore them in the full swap and mask corresponding weight columns at the last position. Require exact rollback from the saved columns and verify both rotation controls.

Keep the [two readouts](experiments/cale/pivot_tributary_gpu.py) separate. Both recompute layers 36–39. Only the primary readout recomputes the layer 35 MLP. The [audit](experiments/cale/pivot_tributary_audit.py) validates identities and output ranks. The [report](experiments/cale/pivot_tributary_report.py) checks both signs for each predeclared contrast. Retain every original failure, every competitor and both blocks. The [viewer](experiments/cale/pivot_tributary_view.py) displays scope, strict wins, losses and signed gap changes. Keep raw scores, private column packs and generated reports local.

The runtime maps layer 35 from `full_attention` in the source configuration to `indexed_attention`. Verify the runtime name and the BF16 matrix before the first layer. The descriptive recovery counts track the same strict losses, recoveries and new losses. They have no role in the registered decision.

## Value gain and head transport

[Studies 632–637](experiments/cale/PIVOT_CROSSFLOW.md) cross two sentence frames and two verbs on 192 new stems. Run [628–631](#isolating-a-layer-36-mediator) first. Keep the prior measurements, summary and calibrated axes. The three workers have 48 batches each. Allow room for the new private copies of BF16 activations, projected values, gains and additive operands. Use Bash in the existing model environment. The CPU [known-effect fixture](tests/test_cale_pivot_crossflow_synthetic.py) exercises the entire design with artificial scores.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_crossflow*.py
dest=experiments/cale
data=$dest/pivot-632
mkdir "$data"
OO="$OUT/crossflow-private"
mkdir "$OO"
OLD="$OUT/chicory-private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_crossflow_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_crossflow_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_crossflow_stage prefix
run_crossflow_stage gpu
python -m experiments.cale.pivot_crossflow_report
python -m experiments.cale.pivot_crossflow_view
python -m pytest -q tests/test_cale_pivot_crossflow*.py
node tests/test_cale_pivot_crossflow_view.cjs
```

The [plan](experiments/cale/pivot_crossflow.py) requires matched tokens and both independent blocks. The [prefix pass](experiments/cale/pivot_crossflow_prefix.py) captures the unscaled attention output and gains. Reconstruct every BF16 write before crossing them. The [bridge](experiments/cale/pivot_crossflow_bridge.py) separately rotates streams, features and both, matching the rounded treatment norm. It also moves induced layer 36 head changes across prompts with the same letters and cue. The [readouts](experiments/cale/pivot_crossflow_gpu.py) check permutation and recovery. Verify all previous and current input identities using the [audit](experiments/cale/pivot_crossflow_audit.py).

The [report](experiments/cale/pivot_crossflow_report.py) tests both signs of the registered effects. Keep native BF16 decisions, two-row FP64 diagnostics, live and restricted readouts separate. Each paired comparison retains every stem. Inspect the [numerical tests](tests/test_cale_pivot_crossflow_report.py) and [view](experiments/cale/pivot_crossflow_view.py). Rows of the 4 by 4 table are recipients and columns are donors. Preserve only the code, templates, input digest and aggregate written findings in this public tree. The [diagnostic](experiments/cale/pivot_crossflow_limits.py) checks original and opposite question eligibility, and distinguishes equal totals from identical strict outcomes. This post-hoc display does not change the registered tests.

## Isolating a layer 36 mediator

[Studies 628–631](experiments/cale/PIVOT_CHICORY.md) use 192 fresh stems and two wordings. Complete [625–627](#early-writer-interventions) first. Keep their native model, calibrated axes, precision files and report. Retain working space for 72 batches of BF16 operands. Use the same three accelerators and Bash environment.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_chicory*.py
dest=experiments/cale
data=$dest/pivot-628
mkdir "$data"
OO="$OUT/chicory-private"
mkdir "$OO"
OLD="$OUT/senna-private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_chicory_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_chicory_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_chicory_stage prefix
run_chicory_stage gpu
python -m experiments.cale.pivot_chicory_report
python -m experiments.cale.pivot_chicory_view
python -m pytest -q tests/test_cale_pivot_chicory*.py
node tests/test_cale_pivot_chicory_view.cjs
```

The [plan](experiments/cale/pivot_chicory.py) pairs opposite queries at fixed letters. The [prefix pass](experiments/cale/pivot_chicory_prefix.py) seals the operands through layer 35. The [interventions](experiments/cale/pivot_chicory_bridge.py) separate the changed residual from the induced layer 36 writes, then insert and restore head 22 before the output projection. Include adjacent heads and matched rotations. The [suffix run](experiments/cale/pivot_chicory_gpu.py) scores each arm with both frozen and recomputed successors. Recovery must restore the exact reference logits. The primary decision uses native BF16. Keep the two-row FP64 score diagnostic separate.

The [audit](experiments/cale/pivot_chicory_report.py) checks both signs in all 48 cells, pairing the whole stem across questions, placements and wordings for the block-stratified bootstrap. The [independent test](tests/test_cale_pivot_chicory_report.py) reconstructs the signed tests, paired effects and strict outcomes. Use the [viewer](experiments/cale/pivot_chicory_view.py) to inspect failed cells as well as passing ones. Keep all raw, derived and rendered outputs private.

## Early writer interventions

[Studies 625–626](experiments/cale/PIVOT_SENNA.md) rank 73 residual writes on 192 new lists and test a single winner on 192 other lists. Run [621–624](#layer-36-head-and-carry-tests) first. Keep the prefix records, report and calibrated axes. Use Bash and the same three-accelerator environment. Each worker holds 24 batches of hidden states, permuted copies and the last-position operands in host memory.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_senna*.py
dest=experiments/cale
data=$dest/pivot-625
mkdir "$data"
OO="$OUT/senna-private"
mkdir "$OO"
OLD="$OUT/rooibos-private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_senna_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_senna_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_senna_stage prefix
python -m experiments.cale.pivot_senna_rank
run_senna_stage gpu
python -m experiments.cale.pivot_senna_report
python -m experiments.cale.pivot_senna_view
python -m pytest -q tests/test_cale_pivot_senna*.py
node tests/test_cale_pivot_senna_view.cjs
```

The [design](experiments/cale/pivot_senna.py) uses one wording and both questions on six placements per stem. The [collector](experiments/cale/pivot_senna_prefix.py) reconstructs native BF16 additions at the final position through layer 35, then adds five frozen writes up to the layer 38 pre-MLP residual. Restore both endpoints exactly. Project onto the same calibrated axis as in study 597. The [ranking](experiments/cale/pivot_senna_rank.py) sees no logits. Use only the single-B cells of blocks 1 and 2 for selection. Preserve the selection file before replay. Its hash binds the subsequent scores to the choice.

The [readout](experiments/cale/pivot_senna_gpu.py) uses blocks 3 and 4. Verify all original vocabulary logits before transmitting each projected intervention along the frozen path. Within each of the 24 held-out cells test six contrasts against zero and four absolute controls. The [audit](experiments/cale/pivot_senna_report.py) uses exact one-sided sign tests with direction and quarter checks. Require all eight cells in a context. The [independent checks](tests/test_cale_pivot_senna_report.py) recompute the selection and every signed test from the three workers. Run the [viewer](experiments/cale/pivot_senna_view.py) after the audit. Keep all intermediate tensors, measurements and generated files private.

### Readout precision for head 22

[Study 627](experiments/cale/pivot_cacao.py) uses another 192 stems in two blocks. Preserve the same shell, source, calibrated axes, 621 report and 625 prefix records. Keep the native BF16 arithmetic and pass the same final mixer vectors to a second two-row FP64 inner product. No re-normalization or additional model run for the precision comparison. Recheck the original threshold in both blocks.

```sh
python -m pytest -q tests/test_cale_pivot_cacao*.py
mkdir "$dest/pivot-627"
run_cacao() {
  local pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_cacao_gpu "$dest/pivot-627" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_cacao
python -m experiments.cale.pivot_cacao_report
python -m pytest -q tests/test_cale_pivot_cacao*.py
```

The [paired analysis](experiments/cale/pivot_cacao_report.py) records sign transitions including ties against every absolute control. The [audit](tests/test_cale_pivot_cacao_report.py) recomputes the 240 comparisons. Only the native test on XB, last query, streams 1 and 4 alone is primary.

## Layer 36 head and carry tests

[Studies 621–624](experiments/cale/PIVOT_ROOIBOS.md) trace the effect through layer 36 on 384 new stems. First run [617–620](#serial-carry-and-weight-restoration). Retain their report, prefix checksums and private axes. Use Bash, the same environment and three free accelerators. Allow 11 GiB of additional private disk space and sufficient host memory for decoded states and interventions. Each worker caches 48 batches in host memory.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_rooibos*.py
dest=experiments/cale
data=$dest/pivot-621
mkdir "$data"
OO="$OUT/rooibos-private"
mkdir "$OO"
OLD="$OUT/tulsi-private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_rooibos_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_rooibos_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_rooibos_stage prefix
run_rooibos_stage gpu
python -m experiments.cale.pivot_rooibos_report > "$dest/pivot-rooibos.json"
python -m experiments.cale.pivot_rooibos_cases > "$data/cases.json"
python -m experiments.cale.pivot_rooibos_geometry > "$data/geometry.json"
python -m experiments.cale.pivot_rooibos_view > "$dest/pivot-rooibos.html"
python -m pytest -q tests/test_cale_pivot_rooibos*.py
node tests/test_cale_pivot_rooibos_view.cjs
```

The [frozen design](experiments/cale/pivot_rooibos.py) splits 384 stems into blocks of 96. Blocks 1 and 2 form panel one, blocks 3 and 4 form panel two. Each stem has six placements, two wordings and two queries for 9,216 prompts. Each worker takes every third stem per block. The [prefix](experiments/cale/pivot_rooibos_prefix.py) stores native outputs after zero-based layer 35. The [suffix](experiments/cale/pivot_rooibos_gpu.py) checks permutations and restores the full state and vocabulary scores.

At the last token use a donor from the opposite question on the same list. Retain the single projected channel at the layer 38 pre-MLP residual and keep the later writes fixed as in 617. The layer 37 output exchange is p7. For u31, insert only the layer 36 output with the recipient layer 37 attention and MLP writes fixed. For u60, retain the recipient layer 36 output and use the donor layer 37 writes. Rebuild sums in native BF16 order. For u1, change only the input to layer 36. For u30, change everything at layer 36 except this input. Isolate the exchange and restoration of the two final products in each contrast.

The [projection code](experiments/cale/pivot_rooibos_producers.py) swaps 128 input coordinates for each of heads 21, 22 and 23 before the layer 36 attention output projection. Use zero-based head indices. Hold the injection gain with its recipient. The converse test starts from the donor state, restores that head alone and holds the donor gain. Compare head 22 with both absolute neighbor effects. Repeat the weight interventions of 619 at layer 36 on three complete projection banks and on the 128 columns of head 22 alone. Keep routing and other operands fixed. For the solo head comparison the original and swapped head inputs use the same edited projection. Verify the unchanged full tensor after each restoration.

The [report](experiments/cale/pivot_rooibos_report.py) and [independent audit](tests/test_cale_pivot_rooibos_audit.py) check 359,424 one-sided comparisons against .025/524288. Require consistent results in all 32 cells per context. Keep 96-stem tests distinct from the two 192-stem recovery panels. The [case counts](experiments/cale/pivot_rooibos_cases.py) track p7, u31 and u1 losses against the original p0. The [recovery audit](tests/test_cale_pivot_rooibos_recovery.py) reconstructs lost-item intersections, gains, new losses and grouped intervals from token IDs. Use 10,000 draws stratified by block, keeping eight inputs per stem and context together. The supplemental [geometry](experiments/cale/pivot_rooibos_geometry.py) measures the squared projection fraction at A38, signed alignment and placement ordering. Only the first-to-last direction enters these summaries. Use the reverse direction to check the origin shift. These descriptive diagnostics do not change any preselected decision. Check all 3,840 selections in the [offline comparison](experiments/cale/pivot_rooibos_view.py). Keep all worker files, activation tensors, digests of individual weight banks and generated reports private.

## Serial carry and weight restoration

[Studies 617–620](experiments/cale/PIVOT_TULSI.md) ask which layer 37 operands drive a frozen direction through the final mixer. First reproduce [613–616](#joint-products-and-original-operands) and keep its inputs, report and axes. Reuse the same environment. Use three available devices and a new private working directory with at least 5 GiB of space.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_tulsi*.py
dest=experiments/cale
data=$dest/pivot-617
mkdir "$data"
OO="$OUT/tulsi-private"
mkdir "$OO"
OLD="$OUT/hyssop-private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_tulsi_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_tulsi_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_tulsi_stage prefix
run_tulsi_stage gpu
python -m experiments.cale.pivot_tulsi_report > "$dest/pivot-tulsi.json"
python -m pytest -q tests/test_cale_pivot_tulsi*.py
python -m experiments.cale.pivot_tulsi_cases > "$data/cases.json"
python -m experiments.cale.pivot_tulsi_view > "$dest/pivot-tulsi.html"
node tests/test_cale_pivot_tulsi_view.cjs
```

The [fixed design](experiments/cale/pivot_tulsi.py) excludes all prior symbol sets. Read layer 36 from the [prefix](experiments/cale/pivot_tulsi_prefix.py). The [suffix](experiments/cale/pivot_tulsi_gpu.py) verifies native and permuted batches. It restores layer 37 after editing, verifies layer 38 after undoing the projected change and compares both the layer 39 state and the complete vocabulary. The answer path starts at the last token. Keep all writes after the pre-MLP residual at layer 38 native. Switch the layer 37 output under the native (p) and donor (d) layer 38 attention writes. In each background compare streams 1+4 and 2+3 alone and restored. Use both signs of the length-matched readout control from 613.

Rebuild the [five operands](experiments/cale/pivot_tulsi_producers.py) in BF16 in their original order. The attention write includes injection gains. The shared output includes its sigmoid gate. The MLP gain multiplies the sum of routed and shared outputs. For each single operand and the whole MLP write, switch just that source or everything else, then isolate or restore the two selected final products for each contrast. Compare each arm with two rotations and two peer directions. Treat the single-B, equal-endpoint and no-B lists separately.

Perform the [weight interventions](experiments/cale/pivot_tulsi_weights.py) on real, transient BF16 projections at both endpoints. Form a basis Q from the four blocks of the frozen direction. Form the orthogonal control basis R by appending their one-coordinate cyclic shifts to the QR factorization. Compare W minus Q(QᵀW) with W plus and minus R(QᵀW). Measure actual perturbation length, direction and projection after rounding. Restore each weight tensor exactly before the next bank. For each replay keep operator inputs, selected experts, routing weights and injection gains fixed. Use the edited donor minus the edited recipient with the unedited recipient as origin. Contrast each native transfer against the three weight interventions, once for the entire carry and once for that individual write.

The [paired report](experiments/cale/pivot_tulsi_report.py) and [independent audit](tests/test_cale_pivot_tulsi_audit.py) cover 119,808 directional tests. Use the original eligibility, length and sign gates, the .025/131072 threshold and 10,000 matched bootstrap draws. The [recovery rule](experiments/cale/pivot_tulsi_cases.py) now tracks p7 losses relative to p0. Restore 1+4 via p23 and 2+3 via p14. Cluster the eight related inputs for each stem when summarizing a panel. Check all 576 choices in the [offline comparison](experiments/cale/pivot_tulsi_view.py). Keep activations, matrix digests, scores and generated files private.

## Joint products and original operands

[Studies 613–616](experiments/cale/PIVOT_HYSSOP.md) compare the paths into and out of the final residual signal. First reproduce [609–612](#frozen-runner-and-final-mixer) and retain its report and inputs. Use the same environment and a fresh private folder for the new activation files. Copy only the fixed axes into it from the earlier run. Allow at least 4.5 GiB free and choose three idle GPU indices.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_hyssop*.py
dest=experiments/cale
data=$dest/pivot-613
mkdir "$data"
OO="$OUT/hyssop-private"
mkdir "$OO"
OLD="$OUT/lovage-private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_hyssop_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_hyssop_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_hyssop_stage prefix
run_hyssop_stage gpu
python -m experiments.cale.pivot_hyssop_report > "$dest/pivot-hyssop.json"
python -m pytest -q tests/test_cale_pivot_hyssop*.py
python -m experiments.cale.pivot_hyssop_cases > "$data/cases.json"
python -m experiments.cale.pivot_hyssop_signal > "$data/signal.json"
python -m experiments.cale.pivot_hyssop_view > "$dest/pivot-hyssop.html"
node tests/test_cale_pivot_hyssop_view.cjs
```

The [fixed design](experiments/cale/pivot_hyssop.py) uses two new disjoint panels of 96 stems each. Test both endpoint questions, two wordings and six list placements. Keep the axes, channel 140 clamp, four reference directions and four original metrics from 609. The [prefix pass](experiments/cale/pivot_hyssop_prefix.py) saves layer 37 outputs. The [suffix pass](experiments/cale/pivot_hyssop_gpu.py) verifies both true endpoints of every decomposition, full-vocabulary recovery and batch permutation.

For each of the two direct interventions N to P and H to D, switch every subset of the four gated, normalized streams before taking their BF16 mean. In the [mixer](experiments/cale/pivot_hyssop_mixer.py) bit 0 is stream 1. The masks 9 and 6 select 1+4 and 2+3. Label 7 without an m denotes the full endpoint as in 609. With the other two streams fixed, take the joint change minus both individual changes at each background. Test the sign in both directions. A small mean by itself cannot prove additivity.

For a second control, keep the direction of the change from switching 2+3 at the 2,048-dimensional readout, and its negative. Match the realized length of 1+4 independently for each example by 22 steps of bisection under BF16 rounding. Use the same procedure when restoring the pair. Check both the worker-wise norm ratio and coverage per cell. Compare the 1+4 effects with both absolute controls. Compute the unscaled 2+3 contrast independently.

For the upstream intervention form all eight layer 38 residuals by combining the native or opposite carry, linear attention output and stream gains. Project the difference from native onto the frozen direction. Change only A in the final sum with the three other writes held fixed to their native values. Compare insertion and removal for carry, content, gain and the complete attention write. This tests the input to a single projected path. It holds indirect changes through M, T and L out of this comparison.

The [report](experiments/cale/pivot_hyssop_report.py) and [independent audit](tests/test_cale_pivot_hyssop_audit.py) cover 103,680 one-sided comparisons. Require both panels and all corresponding cell, control and direction checks. Use the fixed .025/131072 threshold and the same 10,000 paired resamples as 609. The [recovery analysis](experiments/cale/pivot_hyssop_cases.py) instead resamples all eight related inputs per stem together, independently within each panel. It drops zero-loss resamples from conditional rates only and records the number retained. Apply the descriptive recovery rule per panel. The [post hoc signal check](experiments/cale/pivot_hyssop_signal.py) verifies the complementary operand identity of the opposite cue. It uses only the first-to-last direction to measure signed alignment with the full projected difference. The [offline interface](experiments/cale/pivot_hyssop_view.py) covers 1,536 selections. Keep all generated scores, private states and local reports outside the published tree.

## Frozen runner and final mixer

[Studies 609–612](experiments/cale/PIVOT_LOVAGE.md) test the direct residual effect against a competitor chosen before any intervention. First reproduce [605–608](#four-residual-writes) and retain its report and inputs. Use the same environment and a fresh private folder for the new activation files. Copy only the fixed axes into it from the earlier run. Allow at least 4.5 GiB free and choose three idle GPU indices.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_lovage*.py
dest=experiments/cale
data=$dest/pivot-609
mkdir "$data"
OO="$OUT/lovage-private"
mkdir "$OO"
OLD="$OUT/private"
cp "$OLD/axes.safetensors" "$OO/"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_lovage_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_lovage_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_lovage_stage prefix
run_lovage_stage gpu
python -m experiments.cale.pivot_lovage_report > "$dest/pivot-lovage.json"
python -m pytest -q tests/test_cale_pivot_lovage*.py
python -m experiments.cale.pivot_lovage_cases > "$data/cases.json"
python -m experiments.cale.pivot_lovage_geometry "$SOURCE" > "$data/geometry.json"
python -m experiments.cale.pivot_lovage_view > "$dest/pivot-lovage.html"
node tests/test_cale_pivot_lovage_view.cjs
```

The [design](experiments/cale/pivot_lovage.py) fixes 192 fresh stems. Verify the [prefix](experiments/cale/pivot_lovage_prefix.py) and [suffix](experiments/cale/pivot_lovage_gpu.py) separately. Change the last residual A before the layer 38 MLP. Hold the layer 39 shared product 140 fixed on every branch. Keep native MLP and attention writes in the first comparison (p0 to p7). Use changed writes in the second (d0 to d7). The change d7 minus p0 includes every altered write. Each cell has 96 stems. Score all five directions and all 55 paired comparisons. Keep original second-place multiplicity and the ID of the highest scoring non-target from each native run.

The [detached calculation](experiments/cale/pivot_lovage_mixer.py) crosses value, inverse RMS and mixing gate, using bit weights 1, 2 and 4. Switch one raw stream while holding normalization and gate at the source, or one whole gated contribution before averaging. Alternate between inserting the change alone and removing it from the target condition. For raw streams the reference change is value only. Project the mixed difference onto the B vocabulary weight row and cast back to BF16. Separately switch the B logit alone between the two actual head outputs, which implements a row-specific input intervention because the head is linear. Compare final states and all vocabulary scores after undoing the original edit.

Use the [report](experiments/cale/pivot_lovage_report.py) and [audit](tests/test_cale_pivot_lovage_audit.py) for 126,720 directional tests and paired bootstrap intervals. Replicate the B loss and runner-up rule in each panel separately. Count strict hits with margin at most two logits separately from larger margins. Exclude new ties and tied native runners from the identity comparison. Keep the [distinct stem counts](experiments/cale/pivot_lovage_cases.py) descriptive. The [output geometry check](experiments/cale/pivot_lovage_geometry.py) is a post hoc diagnostic. Use the actual dot product of the other letter row with the B row divided by the squared norm of the B row. Multiply this ratio by the observed direct change in the B logit to predict the other endpoint change for the projected vector. Compare with the BF16 observation and a zero-change reference. The private raw files, activations and model parameters stay outside the published study.

## Four residual writes

[Studies 605–608](experiments/cale/PIVOT_CLARY.md) trace a previously observed negative change in the difference between two endpoint scores. Run [601–604](#live-residual-test) first. Keep its report and worker files and the earlier frozen axes in place. Use Bash in the same model environment, with the same source checkpoint and packed skeleton. The private folder needs at least 4.5 GiB free for 72 activation files. Use a fresh folder for a new run. The examples use GPU indices 0, 1 and 2. Map these to three idle GPUs on your system.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_clary*.py
dest=experiments/cale
data=$dest/pivot-605
mkdir "$data"
OO="$OUT/private"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
run_clary_stage() {
  local stage=$1 pids="" j pid rc=0
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_clary_$stage" "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid" || rc=1; done
  return "$rc"
}
run_clary_stage prefix
run_clary_stage gpu
python -m experiments.cale.pivot_clary_report > "$dest/pivot-clary.json"
python -m pytest -q tests/test_cale_pivot_clary*.py
python -m experiments.cale.pivot_clary_recovery > "$data/recovery.json"
python -m experiments.cale.pivot_clary_view > "$dest/pivot-clary.html"
node tests/test_cale_pivot_clary_view.cjs
```

The [locked design](experiments/cale/pivot_clary.py) uses two new 96-stem panels. The [prefix pass](experiments/cale/pivot_clary_prefix.py) verifies a batch permutation and hashes each layer 37 output. The [suffix pass](experiments/cale/pivot_clary_gpu.py) rechecks the input IDs and weights. At the final answer position, move the layer 38 pre-MLP residual along the frozen direction and four matched controls. Restore the shared channel 140 intermediate product at layer 39 on every branch. Verify that the actual down-projection input intervention reproduces the axis endpoint and that undoing the original residual edit restores all logits.

Each four-bit mask chooses native (0) or changed (1) values for the pre-MLP residual A, layer 38 MLP write M, layer 39 attention write T and layer 39 MLP write L, in order. Preserve the precision and order of the three additions. Compare inserting a single changed value and restoring only that value. For propagated effects, rerun layer 39 for A or M with its sibling fixed. Recompute the last MLP under a crossed attention output and gain for T. The [routing replay](experiments/cale/pivot_clary_routes.py) holds original expert membership first, then original ordered weights, then the routed output. Recompute downstream after each layer 38 change. Attribution to individual steps depends on this order.

The [report](experiments/cale/pivot_clary_report.py) checks 29 contrasts on seven measures. Rebuild all 116,928 one-sided tests, paired bootstrap intervals and 16 factorial terms from the worker files with the [independent audit](tests/test_cale_pivot_clary_audit.py). Keep both panels, prompts, endpoint placements, questions and control families separate for decisions. Ties are excluded from strict wins. The [paired recovery analysis](experiments/cale/pivot_clary_recovery.py) is exploratory. It tracks which original strict wins return under each intervention, any new losses and whether the winning token was previously ranked second. Do not treat repeated prompts as independent stems. Keep inputs, activation files, model material and individual scores private.

## Live residual test

[Studies 601–604](experiments/cale/PIVOT_MACE.md) ask whether the effect of one fixed direction survives when the rest of the model can respond. First run [597–600](#residual-direction). Keep OUT pointing at that run and reuse its private direction file unchanged. Use Bash and the same model environment on three GPUs. Keep all traces, logits and model material private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_mace*.py
dest=experiments/cale
data=$dest/pivot-601
mkdir "$data"
OO="$OUT/private"
echo "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a  $OO/axes.safetensors" | sha256sum -c -
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_mace_gpu "$data" "$PACKED" "$SOURCE" "$OO" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
python -m experiments.cale.pivot_mace_report > "$dest/pivot-mace.json"
python -m pytest -q tests/test_cale_pivot_mace*.py
python -m experiments.cale.pivot_mace_summary > "$data/summary.json"
python -m experiments.cale.pivot_mace_losses > "$data/losses.json"
python -m experiments.cale.pivot_mace_view > "$dest/pivot-mace.html"
node tests/test_cale_pivot_mace_view.cjs
```

The [design](experiments/cale/pivot_mace.py) specifies two new panels and the endpoint patterns, instructions and cues used in the preceding run. The [GPU pass](experiments/cale/pivot_mace_gpu.py) replaces only the last pre-MLP residual at layer 38. Run the rest of that layer and all of layer 39 again. Require prefix preservation, permutation invariance, unchanged native reconstruction and full-vocabulary recovery after subtracting the actual rounded move.

For each matched direction the binary code HUG chooses the source of all other calculations H, the up value U and the activated gate G at shared channel 140. A one selects the perturbed state. Compare 010 with 000 for the isolated up effect and 111 with 101 for the effect lost by restoring up. Compare 011 with 000 and 111 with 100 for the joint contribution. Direct input clamps at the down projection must agree with the reconstructed 100, 101 and 110 states on every axis batch. The separate fixed comparison freezes the original layer 38 MLP write and layer 39 attention write to replicate the preceding study.

The [independent audit](tests/test_cale_pivot_mace_audit.py) reconstructs the conditional differences, factorial interaction terms, ties, control gates, exact signs and bootstrap intervals from the three worker files. The [viewer](experiments/cale/pivot_mace_view.py) uses only cell summaries. Its nine selectors allow 3,072 combinations. The [descriptive tables](experiments/cale/pivot_mace_summary.py) treat a tie as a separate outcome and display gain and loss counts by type of transition. The [post hoc loss analysis](experiments/cale/pivot_mace_losses.py) classifies unique replacement tokens and checks which losses occurred with unchanged expert sets.

## Residual direction

[Studies 597–600](experiments/cale/PIVOT_CRESS.md) test how much of a final shared-expert response travels along one fixed direction. Run [593–596](#native-up-transfer) first and keep OUT pointing at its output. Use Linux Bash in the same model environment with three GPUs. Keep model material, fitted directions, donor values, hidden states and raw outputs private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_cress*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-597
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$PAIR_DIR"/bank.safetensors "$PAIR_DIR"/library.json "$PAIR_DIR"/up140.safetensors "$OUT/private/"
OO="$OUT/private"
python -m experiments.cale.pivot_cress_axis "$SOURCE" "$PAIR_DIR" "$OO"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_cress_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
sha256sum "$OO"/{bank.safetensors,library.json,up140.safetensors,axes.safetensors} > "$OUT/before.sha256"
run_stage gpu
sha256sum -c "$OUT/before.sha256"
run_stage replay
sha256sum -c "$OUT/before.sha256"
python -m experiments.cale.pivot_cress_report > "$dest/pivot-cress.json"
python -m pytest -q tests/test_cale_pivot_cress*.py
python -m experiments.cale.pivot_cress_breakdown > "$data/breakdown.json"
python -m experiments.cale.pivot_cress_view > "$dest/pivot-cress.html"
node tests/test_cale_pivot_cress_view.cjs
```

The [design](experiments/cale/pivot_cress.py) pairs 24 prompts per stem across six endpoint patterns, two cues and two instructions. Generate the directions from 1,536 earlier prompts before running any new items. The [calibration](experiments/cale/pivot_cress_axis.py) differentiates a smooth FP64 extension of the shared up readout and checks each mean derivative by centered differences. The intervention itself uses BF16. Check the axis digest and inputs before scoring.

For the paired cue swap, the editing function sees only the operands. The two reference edits use either a seeded old scalar for the same cue and wording or the frozen reader threshold. Pool strict hit changes per stem without selection. Check both panels and the six net changes before claiming a general benefit.

For the path test, hold later writes and all other output channels fixed. Insert one projection of the donor residual into the host, then compare full transfer with a transfer lacking that projection. Test both against matched rotations and peer directions. Check the signal and the target gap separately. Product cancellation is descriptive. The [independent audit](tests/test_cale_pivot_cress_audit.py) rebuilds all 6,924 one-sided tests and paired intervals from the worker outputs. The [descriptive breakdown](experiments/cale/pivot_cress_breakdown.py) separates corrected mistakes from ties and reports the ratio of mean paired effects alongside the worst cell ratio.

## Native up transfer

[Studies 593–596](experiments/cale/PIVOT_CASSIA.md) test native one-factor swaps and three terminal writes. Reproduce [589–592](#shared-reader-transfer) first, including extraction of the single-row reader. Keep OUT set to the preceding run. Use Linux Bash and the same model environment on three GPUs. Keep the weights, hidden states, scores and generated files private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_cassia*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-593
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$PAIR_DIR"/bank.safetensors "$PAIR_DIR"/library.json "$PAIR_DIR"/up140.safetensors "$OUT/private/"
OO="$OUT/private"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_cassia_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
sha256sum "$OO"/{bank.safetensors,library.json,up140.safetensors} > "$OUT/before.sha256"
run_stage gpu
sha256sum -c "$OUT/before.sha256"
run_stage replay
sha256sum -c "$OUT/before.sha256"
python -m experiments.cale.pivot_cassia_report > "$dest/pivot-cassia.json"
python -m pytest -q tests/test_cale_pivot_cassia*.py
python -m experiments.cale.pivot_cassia_errors > "$data/errors.json"
python -m experiments.cale.pivot_cassia_product > "$data/product.json"
python -m experiments.cale.pivot_cassia_view > "$dest/pivot-cassia.html"
node tests/test_cale_pivot_cassia_view.cjs
```

[Freeze the design](experiments/cale/pivot_cassia.py) before scoring. The 576 fresh letter sets form three scenarios with two independent panels apiece. Within each panel, keep the two placements, both cues and both instructions paired by stem. Transfer the up value, activated gate or both only at the last token. Validate physical removal of up row 140 against setting just its product to zero. Recheck all logits after restoration.

To isolate a write, change just that part of the host to the donor value. For the holdback test, subtract the result with that write restored from the full donor result, using the host gate and downstream context throughout. Inspect the sign of the up change separately from B and the B-versus-alternate gap. Positive up means toward the donor class. A positive oriented B score or gap favors the original target relative to the other cue. Read the gate failures and the paired controls before interpreting a direction. The [independent audit](tests/test_cale_pivot_cassia_audit.py) reconstructs all 29,952 tests and paired intervals from the worker files.

The [case breakdown](experiments/cale/pivot_cassia_errors.py) is descriptive. It separates genuine gains from breaking ties, and checks the totals against all interventions and controls. The exploratory [factor analysis](experiments/cale/pivot_cassia_product.py) reconstructs the interaction term from native operands and reports the corresponding nonadditivity in measured B logits. It is separate from the registered tests.

## Shared reader transfer

[Studies 589–592](experiments/cale/PIVOT_CARAWAY.md) test the previously extracted B reader with no changes on new instructions, positions and sets of letters. Complete [585–588](#shared-channel-responses) first. Keep OUT set to that run. Run these commands in the same Linux Bash environment with three GPUs. Keep previous and current state files, measurements, extracted weights and generated views private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_caraway*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-589
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$PAIR_DIR"/bank.safetensors "$PAIR_DIR"/library.json "$PAIR_DIR"/reader-0.safetensors "$OUT/private/"
OO="$OUT/private"
mkdir "$OO/previous"
cp "$PAIR_DIR"/bounds-*.safetensors "$OO/previous/"
python -m experiments.cale.pivot_caraway_calibrate "$PAIR_DIR" "$OO"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_caraway_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
sha256sum "$OO"/{bank.safetensors,library.json,reader-0.safetensors,controls.json} > "$OUT/before.sha256"
run_stage gpu
sha256sum -c "$OUT/before.sha256"
run_stage replay
sha256sum -c "$OUT/before.sha256"
python -m experiments.cale.pivot_caraway_report > "$dest/pivot-caraway.json"
python -m pytest -q tests/test_cale_pivot_caraway*.py
python -m experiments.cale.pivot_caraway_single "$OO" > "$data/single.json"
python -m experiments.cale.pivot_caraway_view > "$dest/pivot-caraway.html"
node tests/test_cale_pivot_caraway_view.cjs
```

Inspect the [frozen design](experiments/cale/pivot_caraway.py) before running. The thresholds for the two single-row controls use the preceding 3,072 inputs only. Both the reader and the calibration file have fixed hashes. Compare the 48 slices, including failed native questions. Each must also pass on both 48-item halves. HH changes both channel responses, HZ only 223, ZH only 140. Compare all 16,128 one-sided tests with the independent audit. Inspect ties and sign errors on the D minus B contrast separately for both experiments. B64 recomputes only the last dot product at higher precision. All prior activations remain at native precision.

After scoring, [extract and verify one row](experiments/cale/pivot_caraway_single.py). The verification step reads the sealed activations, compares each new classification to the predeclared control and counts disagreements with the model. To reuse this readout call `restore(path, digest)` with the recorded SHA-256 and pass the returned function a batch of unedited last-token shared-expert inputs. Positive means B, negative means another letter, zero means abstain. The threshold was calibrated on earlier labels. This verifier does not generate answers from text.

## Shared channel responses

[Studies 585–588](experiments/cale/PIVOT_CHERVIL.md) separate two product changes with unedited host products fixed. Reproduce [581–584](#shared-context-paths) first. Keep OUT pointed at the preceding private run and SUMAC_PRIVATE at the directory containing the bounds from [569–572](#shared-channel-roles). Use the same Linux Bash working tree and environment. Do not publish the extracted rows or individual measurements.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_chervil*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-585
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$PAIR_DIR"/bank.safetensors "$PAIR_DIR"/library.json "$OUT/private/"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_chervil_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
sha256sum "$OUT/private"/bank.safetensors "$OUT/private"/library.json > "$OUT/before.sha256"
run_stage gpu
sha256sum -c "$OUT/before.sha256"
run_stage replay
sha256sum -c "$OUT/before.sha256"
python -m experiments.cale.pivot_chervil_check "$dest" "$OUT/private" "$SUMAC_PRIVATE" > "$data/reader-check.json"
python -m experiments.cale.pivot_chervil_report > "$dest/pivot-chervil.json"
python -m pytest -q tests/test_cale_pivot_chervil*.py
python -m experiments.cale.pivot_chervil_errors > "$data/discrepancies.json"
python -m experiments.cale.pivot_chervil_view > "$dest/pivot-chervil.html"
node tests/test_cale_pivot_chervil_view.cjs
```

In the [protocol](experiments/cale/pivot_chervil.py) H means a product change from the current cue, O the opposite cue, Z a zero change. The first channel is 223, the second 140. Inspect single replacements and direct differences for necessity and sufficiency of a sign reversal, separately from single-channel deletion and recovery. Reconstruct the products at BF16 precision and all 70,656 one-sided tests. The [extracted reader](experiments/cale/pivot_chervil_reader.py) takes only the native shared input and a sealed pair of rows with four offsets. Check the three readout criteria separately across all 32 slices. The discrepancy analysis is exploratory. The retrospective check on NB and ND is outside the prospective sample.

## Shared context paths

[Studies 581–584](experiments/cale/PIVOT_CAPER.md) use 192 new stems in 3,072 prompts. Complete [577–580](#shared-direction-library) first in a disposable checkout. Leave OUT set to the previous private run directory and retain the previous data, checkpoint, tokenizer and environment. Use Bash on Linux. The sealed library digest in the [protocol](experiments/cale/pivot_caper.py) must match exactly. Record any differences as a separate replication.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_caper*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-581
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$PAIR_DIR"/bank.safetensors "$PAIR_DIR"/library.json "$OUT/private/"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_caper_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
sha256sum "$OUT/private"/bank.safetensors "$OUT/private"/library.json > "$OUT/before.sha256"
run_stage gpu
sha256sum -c "$OUT/before.sha256"
run_stage replay
sha256sum -c "$OUT/before.sha256"
python -m experiments.cale.pivot_caper_report > "$dest/pivot-caper.json"
python -m pytest -q tests/test_cale_pivot_caper*.py
python -m experiments.cale.pivot_caper_view > "$dest/pivot-caper.html"
node tests/test_cale_pivot_caper_view.cjs
```

All bits are in A, M, T order. A is the post-attention residual of layer 38. M and T are the actual writes of MLP 38 and attention 39 including their gains. One selects the unedited signal and zero selects the state with U removed. Require both endpoints to recover exactly. Store all intermediate states and per-prompt data locally. Compare all seven changes from 000 in the four coordinates. Separately apply both fixed codes at the live input and swap gate and up factors across questions on the same string. Run the independent score audit, the 44,544 directional tests and the offline chart checks. Report strict answers separately from shifts in model scores.

## Shared direction library

[Studies 577–580](experiments/cale/PIVOT_DILL.md) cross the direction and magnitude on 3,072 unseen inputs. In a disposable checkout, first complete [573–576](#shared-input-coordinates). Keep OUT set to that prior private run directory. Use the same checkpoint, tokenizer, environment and working directory. Run in Bash on Linux. Keep the two codes and the per-item database private alongside the checkpoint.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_dill*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-577
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$OUT/private/"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_dill_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
python -m experiments.cale.pivot_dill_library "$PAIR_DIR" "$OUT/private"
sha256sum "$OUT/private"/{bank,codes}.safetensors "$OUT/private"/library.json > "$OUT/before.sha256"
run_stage gpu
sha256sum -c "$OUT/before.sha256"
run_stage replay
sha256sum -c "$OUT/before.sha256"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -m experiments.cale.pivot_dill_adapter "$data" "$PACKED" "$OUT/private" "$j"
done
python -m experiments.cale.pivot_dill_report > "$dest/pivot-dill.json"
python -m pytest -q tests/test_cale_pivot_dill*.py
python -m experiments.cale.pivot_dill_view > "$dest/pivot-dill.html"
node tests/test_cale_pivot_dill_view.cjs
```

Build the two codes only from prior unedited and U-removed states. The [protocol](experiments/cale/pivot_dill.py) defines 99,072 one-sided tests. For each question x denotes its own signal and y the opposite question. In `xy` the first letter selects direction and the second selects magnitude. Check direction at both lengths, both lengths at fixed direction, the interaction and direct direction-vs-length tests. Require all specified signs in both panels and both wordings. Reproduce the output with [the adapter](experiments/cale/pivot_dill_adapter.py) and all trials with the independent audit. The adapter reads only the native shared input and the fixed bank for intervention. The verifier separately reads native recipient state and saved scores to check agreement. The model, matched weights and 39th layer binding (zero-based) are required.

## Shared input coordinates

[Studies 573–576](experiments/cale/PIVOT_ANISE.md) test the four incoming directions on new strings. In a disposable checkout complete [569–572](#shared-channel-roles) first and keep its private OUT directory. Use the same environment, checkpoint and working directory. Keep all weights, activations, per-item scores, membership lists and generated reports private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_anise*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-573
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR"/path-[012].safetensors "$OUT/private/"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_anise_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
run_stage gpu
python -m experiments.cale.pivot_anise_strata > "$data/strata.json"
cp "$data/strata.json" "$OUT/strata.json"
run_stage replay
cmp "$data/strata.json" "$OUT/strata.json"
python -m experiments.cale.pivot_anise_report > "$dest/pivot-anise.json"
python -m pytest -q tests/test_cale_pivot_anise*.py
python -m experiments.cale.pivot_anise_view > "$dest/pivot-anise.html"
node tests/test_cale_pivot_anise_view.cjs
```

Read the [protocol](experiments/cale/pivot_anise.py) before inspecting the answers. The stratum file uses the twelve smallest signed original margins in each cell and is hashed before replay. Recompute all 512 shared intermediates in the original input dtype. Verify full-vocabulary restoration. Require the independent audit to reproduce 67,968 tails, diagnostics gates and all paired intervals. In `words`, check both `rot` and `peer` signs across both panels and wordings. `add_span` inserts the four-coordinate minimum-norm signal. `cut_span` removes it from the native input. `bypass` clamps the two products, and `through` subtracts that effect. The half test subtracts half the total shared effect from the candidate only. Use `majority` for the joint negative-B test. The energy share is a ratio of squared input lengths.

## Shared channel roles

[Studies 569–572](experiments/cale/PIVOT_SUMAC.md) separate the two channels on 192 fresh stems with six boundary layouts. Complete [565–568](#shared-channel-replay), including the pair archive. Keep its private output directory as PREVIOUS. Run from the same disposable checkout and use the same checkpoint. Keep all private assets and item-level outputs local.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_sumac*.py
PREVIOUS=$OUT
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-569
mkdir "$OUT/private" "$data"
PAIR_DIR="$PREVIOUS/private"
cp "$PAIR_DIR/shared-223-140.safetensors" "$OUT/private/"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_sumac_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
run_stage gpu
run_stage replay
python -m experiments.cale.pivot_sumac_report > "$dest/pivot-sumac.json"
python -m pytest -q tests/test_cale_pivot_sumac*.py
python -m experiments.cale.pivot_sumac_view > "$dest/pivot-sumac.html"
node tests/test_cale_pivot_sumac_view.cjs
```

Check the [locked design](experiments/cale/pivot_sumac.py) before analysis. Each worker holds both endings for every third stem. Restore stem order before computing paired differences. The audit reconstructs each endpoint separately from worker indices. Require 120,000 one-sided checks, complete restoration of logits and agreement across both panels and both wordings. In `words`, require matching nonzero signs for `rot` and `peer` on pathway measures. Letters a and b in effect names are channels 223 and 140. The `gap` is always D minus B. For example, `last.ND_rot_a.B` inside `words` refers to the first channel under the two rotated controls. Read `diff` for last minus first comparisons. Inspect weight displacement ratios before interpreting native edits. The full exchange can differ due to arithmetic order even when reloading the original matrices is exact.

## Shared channel replay

[Studies 565–568](experiments/cale/PIVOT_FENNEL.md) screen 512 intermediate channels on the prior BD1 panel. Use a disposable private checkout with the study 561 prerequisites, the three regenerated 561 score files and their matching report. Run from `labs/circuit_library` with PACKED and SOURCE set as in 553. Use three free GPUs, adjusting device mapping for your host. Keep the activation files, weight slices and request-level data private.

```sh
set -euC
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_cale_pivot_fennel*.py
OUT=$(mktemp -d)
dest=experiments/cale
data=$dest/pivot-565
mkdir "$OUT/private" "$data"
run_stage() {
  pids=""
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$j python -um "experiments.cale.pivot_fennel_$1" "$data" "$PACKED" "$SOURCE" "$OUT/private" "$j" ${2:+$2} &
    pids="$pids $!"
  done
  rc=0
  for pid in $pids; do wait "$pid" || rc=1; done
  test "$rc" = 0
}
run_stage gpu
python -m experiments.cale.pivot_fennel_select > "$data/ranking.json"
# Preserve a copy of the frozen ranking before scoring the held-out inputs.
cp "$data/ranking.json" "$OUT/ranking.json"
run_stage replay
run_stage replay --verify-ties
cmp "$data/ranking.json" "$OUT/ranking.json"
python -m experiments.cale.pivot_fennel_report > "$dest/pivot-fennel.json"
python -m experiments.cale.pivot_fennel_view > "$dest/pivot-fennel.html"
python -m pytest -q tests/test_cale_pivot_fennel*.py
node tests/test_cale_pivot_fennel_view.cjs
# Only when the first passing pair is 223 and 140.
CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.pivot_fennel_bundle "$PACKED" "$SOURCE" "$OUT/private"
```

The [protocol](experiments/cale/pivot_fennel.py) fixes the split, channel counts, effects, controls and thresholds. Only the discovery rows are used for sorting. The validation loader checks every sealed terminal-state hash and recomputes the ranking. Compare `insert` with the effect lost in `block`, then with loss under actual column deletion in `delete`. Rotation and peer contrasts have separate eligibility flags. Inspect `words` for signs replicated across both instructions and panels. The primary `passing` list is restricted to D last and U1 and requires both score endpoints to clear both control families plus a direct half-effect test against rotations. Even a passing prefix is only the smallest in the tested order if no smaller tested prefix passes.

Use identical copies of the 561 report and all files referenced in the frozen ranking when replaying across hosts. The earlier report is checked byte for byte. Only the calculated norm ratios tolerate a difference of up to eight floating-point spacings, with no change to the 5% eligibility rule, selected IDs, scores or ordering.

The recorded discovery order averages the two instruction means. As a separate numerical check the raw sum determines ties by ascending ID. Both orders must select the same sets for every prefix and both peer groups. The second replay uses the raw-sum ordering and checks every score and intervention Gram matrix. The optional private artifact stores only the two output columns. It needs the same model, modulation signals and channel inputs. Its reload test covers the three intermediate inputs in the native recipient on 3,072 prompts.

## Shared expert crossings

[Studies 561–564](experiments/cale/PIVOT_CUMIN.md) separate the two letter scores and cross the shared expert output with its outer gate at layer 39. Use the private study 541 environment and the prerequisites for 557 including the input manifests through 557 and frozen 403 and 414 directions. Run from `labs/circuit_library` with PACKED and SOURCE as in 553. Choose three free GPUs, adjusting CUDA_VISIBLE_DEVICES below for your host. Keep the six original head blocks and two late columns per worker, intermediate states and individual measurements private.

```sh
python -m pytest -q tests/test_cale_pivot_cumin.py tests/test_cale_pivot_cumin_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-561" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_cumin_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_cumin_gpu "$OUT/pivot-561" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-cumin.json"
test ! -e "$dest/pivot-cumin.html"
mkdir -p "$dest/pivot-561"
for j in 0 1 2; do
  file="pivot-561/cumin-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
python -m experiments.cale.pivot_cumin_archive "$SOURCE" "$OUT/private"
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_cumin_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-cumin.json"
python -m experiments.cale.pivot_cumin_view > "$dest/pivot-cumin.html"
python -m pytest -q tests/test_cale_pivot_cumin*.py
node tests/test_cale_pivot_cumin_view.cjs
```

[The design](experiments/cale/pivot_cumin.py) fixes the lists, hypotheses, tests and controls. For each edge, the three digits select the recipient context, ungated shared output and outer gate respectively. A zero selects the starting state and a one selects the destination. Compare `value11` with `without116` and `without129` before interpreting single-channel swaps. Inspect individual `frames` for eligibility, rotation matching and correction error. Use `words` to check signs replicated across two panels and both instructions. Only `last` has the ending as ground truth. A larger gap need not change a strict win. The archive check reads original checkpoint tensors and compares 24 saved blocks or columns. The local report audit recomputes the directional tests and paired intervals. The Node test exercises 12,800 offline explorer settings.

## Conditional head paths

[Studies 557–560](experiments/cale/PIVOT_CLOVE.md) test the interaction of layer 36 head 22 and two components of layer 38 head 5. Use the private study 541 environment and all study 553 prerequisites, including the verified 406 reference, the fixed 403 and 414 directions and the 553 input manifest. Run at the root of `labs/circuit_library` with PACKED and SOURCE as in 553. Use a new output directory with enough CPU memory to hold edited batches until the next layer. Keep the six original head blocks and request-level measurements private.

```sh
python -m pytest -q tests/test_cale_pivot_clove.py tests/test_cale_pivot_clove_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-557" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_clove_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_clove_gpu "$OUT/pivot-557" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-clove.json"
test ! -e "$dest/pivot-clove.html"
mkdir -p "$dest/pivot-557"
for j in 0 1 2; do
  file="pivot-557/clove-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
python -m experiments.cale.pivot_clove_archive "$SOURCE" "$OUT/private"
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_clove_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-clove.json"
python -m experiments.cale.pivot_clove_view > "$dest/pivot-clove.html"
python -m pytest -q tests/test_cale_pivot_clove*.py
node tests/test_cale_pivot_clove_view.cjs
```

[The design](experiments/cale/pivot_clove.py) fixes 384 new stems. A middle distractor is lowercase, both endpoints uppercase. No stem repeats a letter ignoring case. The 64-token alignment, single-token changes and worker digests are checked. The preregistered split excludes unordered case-sensitive middle four, first five and six-letter sets used previously. Report prior overlap separately after converting everything to uppercase.

Delete the layer 36 columns of head 22 across all tokens. Use the neighboring head deletions and two signed quarter turns as separate comparisons. In layer 38 replace the columns of head 5 by zero, only its frozen B/D component U, its remainder R, or the original block. Test the four conditional additions in both states of head 22. Rotate the realized change relative to each edge's starting state. Test R1 minus R0 and each edge with head 22 off minus on. Use the paired control differences. Holding the final native writes fixed after each step yields stage effects. Replace the routed output, gated shared output or MLP gain separately on the updated recipient. Also reset the last P coordinate, then rerun layer 39 with the edited prefix. Check the reset error after rounding. Test P transfer on the original host with T held at the native paired displacement.

Require baseline eligibility, all relevant control geometries, paired exact sign tests in both directions against zero and both absolute controls at 0.025 / 131072, positive net support in every block of 24, then agreement across both panels and both wordings. Run the [independent audit](tests/test_cale_pivot_clove_audit.py) after producing the report to test all 82,944 tails. The Node check validates 512 offline settings. Public tests also exercise the audit with known effects in the absence of the private results.

## Head weight interventions

[Studies 553–556](experiments/cale/PIVOT_MINT.md) edit the layer 38 output projection and recompute the suffix. Run in the private disposable environment of study 541 from the root of `labs/circuit_library`. Use the same packed experts PACKED and original checkpoint SOURCE. The 414 calibration is fixed. Keep the frozen axes of 403 and 414, generate the 406 reference as in the earlier protocols and preserve the input manifests through 549. The model is changed only in device memory. The three original head blocks are stored in private local archives and must never be published. Use a fresh OUT. The local per-item outputs are private.

```sh
python -m pytest -q tests/test_cale_pivot_mint.py tests/test_cale_pivot_mint_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-553" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_mint_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_mint_gpu "$OUT/pivot-553" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-mint.json"
test ! -e "$dest/pivot-mint.html"
mkdir -p "$dest/pivot-553"
for j in 0 1 2; do
  file="pivot-553/mint-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_mint_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-mint.json"
python -m experiments.cale.pivot_mint_view > "$dest/pivot-mint.html"
python -m pytest -q tests/test_cale_pivot_mint*.py
node tests/test_cale_pivot_mint_view.cjs
```

[The frozen design](experiments/cale/pivot_mint.py) holds out 384 new stems with either one or two distractors from the other ending pair. In each panel of 96, test both endings at the two extreme wordings and both cues. Retain worker sequence hashes and confirm the loaded output blocks against the original weights.

For the final 38 output projection use 128 consecutive columns per head. Delete blocks 4, 5 and 6 separately. For head 5 calculate the direction u from 403 as in 406, remove Wuuᵀ or retain only Wuuᵀ. Check both rounded matrices against 406. Compare retaining this direction with the head fully deleted. The other changes start at the original layer. Verify restored weights and all logits after reloading the saved blocks.

Compare with two quarter turns of the realized output change at each token, ordering coordinates by absolute value of the baseline. For head 5 also apply two fixed signed matrix perturbations and separately compare the effects with both adjacent block deletions. Check geometry after rounding by worker and ending, separately for the first 63 tokens and the last position. Run the full model with each edit. In a second forward replay restore every prefix token before 39. On the remaining four routes use the original host plus edited P, T or both from the paired contrast. Keep the other paired component native. Preserve the two original 39 writes except in the joint route which recomputes the MLP. Screen head contributions separately by projecting the unrounded gated writes onto the final paired difference.

Require the registered baseline, controls, sign and block tests at 0.025 / 131072. Test every edit within a wording and the within-stem difference between wordings. Require both fresh panels for replication. Check all 74,592 tails from worker order with the [audit](tests/test_cale_pivot_mint_audit.py). Run the viewer offline with Node to check 768 settings.

## Matched path controls

[Studies 549–552](experiments/cale/PIVOT_BASIL.md) intervene on paired native writes and run the downstream layers again. Run in the private disposable environment of study 541 from the root of `labs/circuit_library`. Use the same packed experts PACKED and original checkpoint SOURCE. The 414 calibration is fixed. Keep the historical screen from 545 and the definitions in pivot_thyme.py. Run the 406 lattice reference as for 545. The raw 545 scores are unnecessary. Use a fresh OUT. The local per-item outputs are private.

```sh
python -m pytest -q tests/test_cale_pivot_basil.py tests/test_cale_pivot_thyme_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-549" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_basil_gpu.py tests/test_cale_pivot_thyme_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_basil_gpu "$OUT/pivot-549" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-basil.json"
test ! -e "$dest/pivot-basil.html"
mkdir -p "$dest/pivot-549"
for j in 0 1 2; do
  file="pivot-549/basil-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_basil_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-basil.json"
python -m experiments.cale.pivot_basil_view > "$dest/pivot-basil.html"
python -m pytest -q tests/test_cale_pivot_basil*.py
node tests/test_cale_pivot_basil_view.cjs
```

[Study 549](experiments/cale/pivot_basil.py) adds a distractor from the other ending pair to positions 2–5 with balanced identities in every set of 24. Use two new 96-stem panels per ending pair. The words, cue switches, donor positions, readouts, exact tests and family thresholds follow [545](#live-paired-writes).

At each exchange record the treatment change after rounding. Within each of four streams, sort by absolute value of the current treatment origin, take adjacent coordinates, rotate them through 90 degrees and undo the sort. Reuse the same displacement with opposite signs at the two controls' respective live origins. Recompute downstream layers for every branch. Inspect realized length ratios and cosines after rounding at every step. The cut clamps the net contributions of both layer 38 branches to the original values in all three variants.

Compare early versus cut to test sensitivity to recomputing 38 after an upstream exchange. Compare all versus am to test the conditional effect of upstream changes with the late contributions fixed to donor values. Require both constituent paths to meet all gates. [The audit](tests/test_cale_pivot_basil_audit.py) verifies shared prefixes, recomputes each contribution and tests all 94,848 tails from unsorted worker rows. Node checks all 320 settings of the offline viewer.

## Live paired writes

[Studies 545–548](experiments/cale/PIVOT_THYME.md) intervene on paired native writes and run the downstream layers again. Run in the private disposable environment of study 541 from the root of `labs/circuit_library`. Use the same packed experts PACKED and original checkpoint SOURCE. The 414 calibration is fixed. The registered trial uses the included aggregate screen and needs no 541 worker scores. Use a fresh OUT. The local per-item outputs are private.

```sh
python -m pytest -q tests/test_cale_pivot_thyme.py tests/test_cale_pivot_thyme_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-545" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_thyme_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_thyme_gpu "$OUT/pivot-545" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-thyme.json"
test ! -e "$dest/pivot-thyme.html"
mkdir -p "$dest/pivot-545"
for j in 0 1 2; do
  file="pivot-545/thyme-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_thyme_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-thyme.json"
python -m experiments.cale.pivot_thyme_view > "$dest/pivot-thyme.html"
python -m pytest -q tests/test_cale_pivot_thyme*.py
node tests/test_cale_pivot_thyme_view.cjs
```

The [registered plan](experiments/cale/pivot_thyme.py) and [selection](experiments/cale/pivot-thyme-screen.json) pin the sites and item hashes. To regenerate the screen, use an empty private directory as SCREEN and run the three workers once on the old 541 AC1 split. Run these commands from the same code directory. Retain the included selection for the registered test, and compare the recomputed sites and the per-worker native digests.

```sh
SCREEN=$(mktemp -d)
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_thyme_screen_gpu "$SCREEN" "$PACKED" "$SOURCE" "$SCREEN" "$j"
done
python -m experiments.cale.pivot_thyme_screen "$SCREEN" > "$SCREEN/screen.json"
diff experiments/cale/pivot-thyme-screen.json "$SCREEN/screen.json"
```

For each native word pair, subtract the last-position states and project on the 414 axis restricted to 0 and 2 (P) or retain all of stream 3 (T). Take the difference across wordings. Sum the dot product of each step increment with the final difference over stems, then divide by total squared final difference. Within each worker average the two shares. Maximize the weakest worker separately for attention and the post-attention branch. Both primary sites fell at layer 38. For the P-specific secondary analysis take the two leading attention sites and leading post-attention site by minimum worker P share. Freeze these decisions before the new prompts. The primary and secondary tests share one statistical budget.

At the last position exchange the net contribution of each listed site between wordings 0 and 3. Apply the replacement to each member of the stem pair. Preserve the prefix, execute fresh attention and expert routing downstream and reinsert original increments to verify recovery. In the cut condition use native net increments for both branches at 38, leaving the upstream change in the residual. Compare early minus cut and all minus late within each item. Check the live answer, P and T separately with the other signal present, their joint bypass and the fresh MLP on top of that shifted bypass. For the two layer 39 write contrasts score the original ending, its partner, the best token outside the pair, the same fixed rival selected at PT, and full-vocabulary winners.

Per ending and frame, compare each sign with zero and both absolute rotation effects by exact paired sign tests. Require p < 0.025 / 262144 and positive net votes in every consecutive 24 stems. Verify baseline and displacement gates as in study 541. Reject any path with a mismatched step and any derived effect with a rejected constituent. Require both panels and reversal across the two directions for a wording-dependent score effect. Positive movement toward the donor has the same sign in both directions. Paired movement is repeated across endings, so do not count them as independent. The 10,000 resamples retain entire stems. Check all 94,848 tails with the [independent audit](tests/test_cale_pivot_thyme_audit.py).

## Crossed wording sources

[Studies 541–544](experiments/cale/PIVOT_SORREL.md) cross the host wording and the sources of two residual signals. Run in the private disposable environment of study 537 from the root of `labs/circuit_library`. Use the same packed experts PACKED and original checkpoint SOURCE. The 414 calibration is fixed. The registered trial needs no 537 worker scores. Use a fresh OUT. The paired output-row snapshots in OUT stay private and must be excluded from publication.

```sh
python -m pytest -q tests/test_cale_pivot_sorrel.py tests/test_cale_pivot_sorrel_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-541" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_sorrel_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_sorrel_gpu "$OUT/pivot-541" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-sorrel.json"
test ! -e "$dest/pivot-sorrel.html"
mkdir -p "$dest/pivot-541"
for j in 0 1 2; do
  file="pivot-541/sorrel-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_sorrel_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-sorrel.json"
python -m experiments.cale.pivot_sorrel_view > "$dest/pivot-sorrel.html"
python -m pytest -q tests/test_cale_pivot_sorrel*.py
node tests/test_cale_pivot_sorrel_view.cjs
```

The [registered plan](experiments/cale/pivot_sorrel.py) fixes four wordings, both cues, 384 new paired stems and three sharded token hashes. Before layer 39 project the paired displacement onto the frozen 414 axis restricted to streams 0 and 2 (P), and keep the full paired difference in stream 3 (T). Cross all 64 choices of host and two source wordings. Keep the host's last attention and MLP additions fixed. Capture the native, changed-write-only, changed-skip-only and joint states with the actual decoder. Compare one or both wording changes in both directions. Distinguish fixing P and T from fixing the resulting absolute values.

For the two extreme wordings, log last-position residuals after attention and the remaining branch at each layer in process memory. Hold both signals at wording 3 and include a rounding bridge. Add differences between individual net writes, or the cumulative difference up to each site, to the frozen terminal representation. Check the sum and final vocabulary scores in both directions. Later layers are not recomputed for each intermediate edit. At the output, subtract the other predicted direction before erasing a component of the row difference, then restore from disk. Inspect the actual drift in the retained projection and native top tokens.

Use the study 537 baseline gates, paired exact tests with both rotations and zero, positive net votes in every consecutive group of 24, and p < 0.025 / 524288. Check the total and each moving stream per worker and ending. The two control norms must be within 5 percent of the actual norm and absolute cosines at most 0.05. Reject zero totals. Keep both endings of each stem together in 10,000 resamples for descriptive intervals. Verify all 172,032 tails with the [independent audit](tests/test_cale_pivot_sorrel_audit.py). For each directed wording effect require both panels and a replicated opposite sign on reversal. Report strict winners, ties and pair scores separately.

After generating the JSON report, run `python -m experiments.cale.pivot_sorrel_competitors "$PACKED"` to recheck the tokenizer and tabulate the descriptive token changes for the C-ending report Answer condition. This follow-up keeps ties separate and leaves the original signed tests unchanged.

## Conditional residual exchanges

[Studies 537–540](experiments/cale/PIVOT_WALNUT.md) compare both directions of three conditional interventions. Run in the private disposable environment of study 533 from the root of `labs/circuit_library`. Use the same packed experts PACKED and original checkpoint SOURCE. The 414 calibration is fixed. The registered trial needs no 533 worker scores. Use a fresh OUT. The paired output-row snapshots in OUT stay private and must be excluded from publication.

```sh
python -m pytest -q tests/test_cale_pivot_walnut.py tests/test_cale_pivot_walnut_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-537" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_walnut_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_walnut_gpu "$OUT/pivot-537" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-walnut.json"
test ! -e "$dest/pivot-walnut.html"
mkdir -p "$dest/pivot-537"
for j in 0 1 2; do
  file="pivot-537/walnut-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_walnut_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-walnut.json"
python -m experiments.cale.pivot_walnut_view > "$dest/pivot-walnut.html"
python -m pytest -q tests/test_cale_pivot_walnut*.py
node tests/test_cale_pivot_walnut_view.cjs
```

The [input plan](experiments/cale/pivot_walnut.py) uses 384 new pairs, four wordings and both cues. Keep the original order and both endings in the same worker. The three workers can also run in sequence on one visible device. Verify token digests, attention, prefix, restoration and the complete original logits. Use the original attention content and gain at the last position of layer 39. P is the projection of the paired difference on the 414 direction restricted to streams 0 and 2. R is the orthogonal remainder before rounding. T is the exchange of stream 3. Split T into its separate 414 projection S and the remainder U.

Cross P, T and R. Test every edge in both directions from its own origin and both signed quarter turns. Insert S or U alone on top of P and PR and remove each from PT and PTR. Compare matched contrasts and six fixed differences, including the conditional effect of T in the presence of P. Record both native maxima, the strict true and paired winners, the paired score gap and the four-configuration conjunction. On the last cue the conjunction requires the original answer on host and write-only and the paired answer on skip-only and joint. For first it requires the original answer throughout.

On the skip branch hold the shifted value and toggle the direct inverse RMS and gate separately, using both rotations of the mixed output displacement paired by magnitude. Partition actual peer disagreements between value alone and full mixing. Project the difference of the two original output rows on the stream 3 direction, remove only that component before rounding and compare both rotated row edits. Restore from disk. Check host winners before considering selectivity.

For each ending and frame use paired exact sign tests against zero and both absolute rotation effects, eligible original performance as in study 533, matched geometry, positive net votes per group of 24 and p < 0.025 / 524288. Require all four wordings and both panels in the same direction. Report pair-wide claims only for both endings. Use opposite directions of addition and removal for a conditional attribution. The 370,560 reserved test slots include tied placeholders for inapplicable metrics. Resample stems as units, retaining wordings and endings in 10,000 draws. Verify the measurements using [the independent audit](tests/test_cale_pivot_walnut_audit.py).

For the separate descriptive comparison run `python -m experiments.cale.pivot_walnut_overlap` after reproducing both 533 and 537 in the same checkout. This uses the two aggregate JSON reports, 414 vectors and the three 537 measurement files. It measures the cosine between two predicted vocabulary directions, the coefficient left after orthogonalization, and pooled squared input displacements at native precision. These checks do not change the statistical family or establish an effect of the orthogonal part by itself.

Run `python -m experiments.cale.pivot_walnut_cases` after 537 to inspect the C-to-A gap for each wording and the few host ties after editing. These are descriptive follow-ups on the same items.

## Residual transfer and output rows

[Studies 533–536](experiments/cale/PIVOT_PECAN.md) test the four residual and write combinations on new stems, then intervene on a calibrated input direction, three mixer inputs and two native vocabulary rows. Start from the environment of study 529 in a disposable private checkout of `labs/circuit_library`. Set SOURCE and PACKED to the same original and packed checkpoints. Keep OUT private. It will hold a local copy of the original output rows for each pair and worker. Do not publish weights. Run each worker once per fresh directory.

```sh
python -m pytest -q tests/test_cale_pivot_pecan.py tests/test_cale_pivot_pecan_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-533" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_pecan_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_pecan_gpu "$OUT/pivot-533" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-pecan.json"
test ! -e "$dest/pivot-pecan.html"
mkdir -p "$dest/pivot-533"
for j in 0 1 2; do
  file="pivot-533/pecan-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_pecan_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-pecan.json"
python -m experiments.cale.pivot_pecan_view > "$dest/pivot-pecan.html"
python -m pytest -q tests/test_cale_pivot_pecan*.py
node tests/test_cale_pivot_pecan_view.cjs
```

The [plan](experiments/cale/pivot_pecan.py) excludes prior unordered sets of the first five letters, middle four and full six through 532. The suffix may overlap. Each frame has 96 stems and both endings. Use the 414 calibration unchanged. At layer 39 hold attention fixed. Compare the 023 swap with the 02 projection of its difference, individual parts of this projection, stream 3, the projection with stream 3 and the complement. Test the complement twice. Start at the host for insertion and at the 023 swap for removal. Form two signed quarter turns within each stream at that origin. Cross the last residual value, inverse RMS and gate independently for the 02 projection and 023. Project the paired output-row difference onto the normalized sum of individually normalized calibration streams 0 and 2. Remove this component or apply each rotated row edit. Score both the host and the shifted state, then restore the rows and check all logits.

Use strict whole-vocabulary wins for the four-way conjunction on each input. For the last cue, the residual determines the expected winner even if the write has the other origin. For the first cue, all four configurations must keep the first letter. Record paired signs for each ending and wording against zero and both absolute control changes. The comparison family reserves 115,200 slots, including tied placeholders for unused metrics. Require a positive net vote per block of 24, exact one-sided p < 0.025 / 524288, eligible native performance, matched geometry and replication across four wordings and two panels. Repeat for both endings before making a pair-wide claim. Require unchanged host decisions before interpreting an output-row effect as selective. Resample all eight observations of each stem together in 10,000 paired bootstrap draws. Separately count stems meeting the conjunction on all eight observations as a descriptive check.

## Native decision paths

[Studies 529–532](experiments/cale/PIVOT_QUINCE.md) compare a single shared channel with wider changes in a final-token write and bypass, and test whether two uses of the inverse RMS transmit the same changes. Use the environment of study 525 from `labs/circuit_library`, with the same original SOURCE, packed experts PACKED, tokenizer and reference measurements. Work in a private disposable checkout. Keep the three study 525 measurement files locally for the separate numerical audit. The fresh comparison does not use those measurements.

```sh
python -m pytest -q tests/test_cale_pivot_quince.py tests/test_cale_pivot_quince_report.py
```

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-529" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_quince_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_quince_gpu "$OUT/pivot-529" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-quince.json"
test ! -e "$dest/pivot-quince.html"
mkdir -p "$dest/pivot-529"
for j in 0 1 2; do
  file="pivot-529/quince-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_quince_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-quince.json"
python -m experiments.cale.pivot_quince_view > "$dest/pivot-quince.html"
python -m experiments.cale.pivot_quince_choices > "$OUT/choices.json"
# Old error replay requires study 525's three local cocoa worker files.
mkdir "$dest/pivot-532"
for j in 1 2; do
  CUDA_VISIBLE_DEVICES=0 python -um experiments.cale.pivot_quince_replay "$dest/pivot-532" "$PACKED" "$SOURCE" "$OUT/private" "$j"
done
python -m pytest -q tests/test_cale_pivot_quince*.py
node tests/test_cale_pivot_quince_view.cjs
```

The [preregistered plan](experiments/cale/pivot_quince.py) excludes the earlier sets of the first five, middle four and full six letters through 528. Save the overlap for the final five separately. Run the 32 frames with each worker in the original order. Record the best alternative to the true token on the intact model before any intervention. Keep incorrect and tied responses. A near example has absolute margin at most 2 logits.

At layer 39 swap the incoming residual streams 0, 2, 3 with those from the other ending of the same list, keeping host attention. Construct five starts in [the worker](experiments/cale/pivot_quince_gpu.py). Exchange one product on the original column, the full shared output before its host sigmoid, the whole MLP write, the residual alone, or both residual and write. Return each to its original host state and compare two quarter-turn controls. Remove the dot contribution to the inverse RMS on stream 0, 3 or both. Change the direct multiplier, the gate input or both while keeping each endpoint vector fixed. Verify exact full-vocabulary restoration. Check rotation lengths and orthogonality globally and per stream in each worker and ending. Only unchanged stream 1 of residual-only transfer has a structural zero exception.

Record correct-vs-fixed and correct-vs-current rival margins, actual and strict wins, and the actual ending vs its peer. Compute per-ending paired signs against zero and both absolute control changes. Use the original 24-stem blocks, at least 24 selected stems, positive net signs in each block and exact p < 0.025 / 524288. Require the same direction for four wordings and two panels, for both removal and reintroduction of an input. There are 460,800 one-sided comparisons. For descriptive uncertainty resample the 96 stems in each panel 10,000 times, retaining both endings and all four wordings. Exclude empty draws from conditional intervals only.

[Token destinations](experiments/cale/pivot_quince_choices.py) are a descriptive follow-up. Inspect all four combinations of source and host residual and write for each input. Count a residual-following pattern only if both unchanged-residual runs give the host answer and both exchanged-residual runs give the paired ending. Report strict winners separately. Check the first cue for invariance.

[The numerical replay](experiments/cale/pivot_quince_replay.py) reuses one intact batch for each of the largest FP64 prediction errors in two previously failed endpoint panels. Inspect the mismatched projection coordinates and inject or repair one at a time. This is a retrospective diagnostic. Restoring a measured reference coordinate is not a prospective forecast.

## Within-stream alignment

[Studies 525–528](experiments/cale/PIVOT_COCOA.md) ask whether a specific term of the normalization within a particular stream mediates a change in score, then test how much precision downstream replay needs. Run from `labs/circuit_library` using the Python 3.12, NumPy, pytest, Node, PyTorch and Qwen4 environment of study 521. The independent audit needs all three private worker measurements.

```sh
python -m pytest -q tests/test_cale_pivot_cocoa.py tests/test_cale_pivot_cocoa_report.py tests/test_cale_pivot_cocoa_pipeline.py tests/test_cale_pivot_cocoa_summary.py
```

Start with the same original SOURCE, packed experts PACKED, tokenizer and 406 reference used for 521. Rerun in a private disposable checkout. Keep individual measurements local. The offline viewer has no external assets.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-525" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_cocoa_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_cocoa_gpu "$OUT/pivot-525" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-cocoa.json"
test ! -e "$dest/pivot-cocoa.html"
mkdir -p "$dest/pivot-525"
for j in 0 1 2; do
  file="pivot-525/cocoa-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_cocoa_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-cocoa.json"
python -m experiments.cale.pivot_cocoa_view > "$dest/pivot-cocoa.html"
python -m pytest -q tests/test_cale_pivot_cocoa*.py
node tests/test_cale_pivot_cocoa_view.cjs
python -m experiments.cale.pivot_cocoa_summary > "$OUT/summary.json"
python -m experiments.cale.pivot_cocoa_diagnostics > "$OUT/diagnostics.json"
```

The [frozen plan](experiments/cale/pivot_cocoa.py) excludes prior stems through 524 using the 521 rules. Record the overlap of final five letters separately. Repeat the 521 stream switches at the last token of layer 39 and exchange the shared scalar pair in both directions between first and last instructions on the same list. At channel 129 measure C−A and at 116 measure D−B, with both the original output column and a copy with the raw pair direction removed. Verify zero displacement when the full column is blocked and exact restoration of the host vocabulary scores.

For each stream use q, c, e from study 521. The [interventions](experiments/cale/pivot_cocoa_path.py) hold the switched gate fixed and vary c and e independently for stream 0, stream 3 and both together. Compare adding each term in isolation with removing it from the full update. Evaluate the joint change minus the sum of single changes separately. Then omit c in 3 or 0+3 in both the direct path and gate inputs and recompute the gate. Record full-vocabulary top tokens and native margins separately for the same-cue endpoints. The primary tests use only two vocabulary rows in FP64.

For the [precision comparison](experiments/cale/pivot_cocoa_cache.py) compute the switched projection in FP32 with TF32 disabled. Keep it unrounded or convert it to BF16 alone or with 2, 4 or 8 packed residual bits per coordinate using the local spacing. Include an independently computed FP64 projection. Add the scalar change times the column in FP64 before rounding and replaying the downstream path. Supply both scalar inputs, upstream state and weights. Never supply a measured target residual. Use the 521 sign and relative error criteria on each panel, for each of three score changes and all four inverse scales, including the paired cue contrasts.

Apply the rotation checks to pooled displacement and to each stream separately, within each worker and ending. For the 37 signed effects require the same direction against zero and both rotated controls. Form the matched contrast before taking magnitudes. Compare absolute prediction errors for all 15 pairs of formats directly against zero in both directions. Require positive net votes in all four blocks of 24 stems and exact p < 0.025 / 524288 in all eight wording and panel cells. There are 399,360 one-sided tests. Use 10,000 bootstrap draws over stems retaining the four wordings together.

The separate diagnostics are post hoc. They compare each native top token before and after term omissions and quantify squared error concentration in the two failed endpoint panels. They never filter cases or change the thresholds.

## Four inverse RMS paths

[Studies 521–524](experiments/cale/PIVOT_GUAVA.md) test which of four normalization factors mediate a single shared product and whether its downstream effect is predictable before restoration. Use the Python 3.12, NumPy, pytest, Node, PyTorch and model environment of study 517. Run from `labs/circuit_library`. The worker audit requires the private measurements produced below. Run the small tensor tests in the PyTorch environment.

```sh
python -m pytest -q tests/test_cale_pivot_guava.py tests/test_cale_pivot_guava_report.py tests/test_cale_pivot_guava_pipeline.py
```

Start with the same original SOURCE, packed experts PACKED, tokenizer and 406 reference used for 517. Rerun in a private disposable checkout. Keep individual measurements local. The offline viewer has no external assets.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-521" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_guava_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_guava_gpu "$OUT/pivot-521" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-guava.json"
test ! -e "$dest/pivot-guava.html"
mkdir -p "$dest/pivot-521"
for j in 0 1 2; do
  file="pivot-521/guava-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_guava_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-guava.json"
python -m experiments.cale.pivot_guava_view > "$dest/pivot-guava.html"
python -m pytest -q tests/test_cale_pivot_guava*.py
node tests/test_cale_pivot_guava_view.cjs
python -m experiments.cale.pivot_guava_summary > "$OUT/summary.json"
```

The [frozen plan](experiments/cale/pivot_guava.py) draws 384 new stems with the exclusions used in 517. The split test records overlaps in the final five letters. Preserve all three worker partitions and token order. Interchange incoming residual streams 0, 2, 3 at the final token of layer 39 with unchanged attention. Cross switched and host scalar pairs from both cues with the two recipient contexts. At 129 read C−A and at 116 read D−B. Compare the original projection and removal of its raw letter-pair component. Block the full column and check exact recipient restoration.

With the restored value and source gate, the mask order is 0, 1, 2, 4, 8, 14, 13, 11, 7, 15. A set bit takes the restored inverse RMS. Then come four more scores for dot alone, energy alone, the fully updated mixer and the source. Read only the two vocabulary rows in FP64. Per stream let q = mean(x²) + 1e−6 at the switched source, c = 2 mean(x·d), e = mean(d²) for displacement d. The norm denominator before taking the inverse square root is q+c+e. Compare one versus no terms and both versus the complementary term. Test both introducing and removing each path. This grid tests branch and term effects separately.

The [source predictions](experiments/cale/pivot_guava_path.py) know both scalar inputs, model weights, upstream state and gains. Geometry uses the source residual and ideal displacement given by the shared sigmoid, projection column, stream gain and scalar step. For a live score it recomputes the gate from the predicted state. Two numerical replays retain an additional 2048-component projection vector computed on the switched input in native BF16 or FP64. They add one scalar times one column before converting back to BF16 and recomputing the downstream write and mixer. Subtract each method’s own source score. No measured target residual or observed mixer change enters a forecast. Accuracy here does not imply an independent model for selecting the scalar.

In each panel of 96 stems × 4 wordings require relative L2 error ≤ 20% and sign agreement ≥ 85% separately. A zero target norm fails the test. For effect replication apply the 517 baseline and rotation rules to both directions. Subtract matched controls before magnitude. For prediction error compare paired absolute errors against zero, with a positive difference favoring the second method. Use p < 0.025 / 262144 and positive net votes in all four blocks of 24. Require all eight wording and panel cells with the same sign. Count 230,400 one-sided tests. The 10,000 bootstrap draws resample stems with all wordings together.

## Mixer paths

[Studies 517–520](experiments/cale/PIVOT_PEACH.md) ask how a single shared channel changes a letter score when the final mixer responds to its input. Work from `labs/circuit_library` with the same Python 3.12, NumPy, pytest, Node and GPU dependencies as study 513. The CPU tests include synthetic cue exchanges and a deliberately failed control. Raw worker measurements are required for the independent audit.

```sh
python -m pytest -q tests/test_cale_pivot_peach.py tests/test_cale_pivot_peach_report.py tests/test_cale_pivot_peach_pipeline.py
```

Start with the same original SOURCE, packed experts PACKED, tokenizer and 406 reference used for 513. Rerun in a private disposable checkout. Keep individual measurements local. The offline viewer has no external assets.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-517" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_peach_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_peach_gpu "$OUT/pivot-517" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-peach.json"
test ! -e "$dest/pivot-peach.html"
mkdir -p "$dest/pivot-517"
for j in 0 1 2; do
  file="pivot-517/peach-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_peach_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-peach.json"
python -m experiments.cale.pivot_peach_view > "$dest/pivot-peach.html"
python -m pytest -q tests/test_cale_pivot_peach*.py
node tests/test_cale_pivot_peach_view.cjs
```

Each of four panels has 96 new stems, two endings, four prompt wordings and two cues. The first five symbols, middle four and complete six are held out as unordered sets using the exclusions in the input plan. Historical overlaps in the final five are counted by the split test. Each worker processes one third of every panel. Keep these partitions unchanged for the token digests and next-stem donors.

At layer 39 hold attention fixed and exchange incoming streams 0, 2, 3 at the final token. Form the switched and host scalar pair at channel 129 or 116. Insert just that pair in the recipient under the original down projection or after removing its raw C−A or D−B component. Check a zero column, endpoint equivalence, restoration of weights, and full recipient logits. The two target rows are read in FP64 on the native mixer. For each restored value enumerate eight combinations of direct inverse RMS, gate value input and gate inverse RMS input. Slot 8 is the switched origin. The two rotations repeat the whole grid. Only slots 0, 1, 2, 4, 6, 7 and 8 enter the registered linear estimands.

Both directions of the cue exchange are saved with the last cue. Compare recipient contexts at fixed donor and donors at fixed recipient on the same list. Subtract paired controls before taking magnitudes. The next-stem donor is descriptive only. Count a replication only if the same direction passes all eight panel and wording cells including baseline and geometry, all four 24-stem blocks, and exact one-sided tests against zero and both absolute rotations at p < 0.025 / 262144. The report checks 139,776 tails. Resample stems with the four wordings together for 10,000 bootstrap draws within each panel. Relative errors with observed mediator corrections measure closure. Only the original linear estimate is a blind prediction.

## Readout precision

[Studies 513–516](experiments/cale/PIVOT_MANGO.md) localize numerical error in the transfer from one shared scalar to a pair of vocabulary scores. Run the checks from `labs/circuit_library` with Python 3.12, NumPy and pytest, plus Node for the HTML check. Use the PyTorch environment of study 509 for model execution. The small tensor tests check the 16 settings, constant controls and exact reversal on native endpoints.

```sh
python -m pytest -q tests/test_cale_pivot_mango.py tests/test_cale_pivot_mango_report.py tests/test_cale_pivot_mango_pipeline.py tests/test_cale_pivot_mango_bits.py
```

Start with the same original SOURCE, packed experts PACKED, tokenizer and 406 reference used for 509. Rerun in a private disposable checkout. Keep individual measurements local. The offline viewer has no external assets.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-513" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_mango_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_mango_gpu "$OUT/pivot-513" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-mango.json"
test ! -e "$dest/pivot-mango.html"
mkdir -p "$dest/pivot-513"
for j in 0 1 2; do
  file="pivot-513/mango-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_mango_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-mango.json"
python -m experiments.cale.pivot_mango_view > "$dest/pivot-mango.html"
python -m pytest -q tests/test_cale_pivot_mango*.py
node tests/test_cale_pivot_mango_view.cjs
python -m experiments.cale.pivot_mango_bits > "$OUT/bits.json"
```

In four independent 96-stem panels, switch only incoming streams 0, 2 and 3 of the last token at layer 39, under unchanged attention. Restore only the selected scalar product at 129 or 116 in its host context, one at a time. Read C−A and D−B respectively. Use the original matrix, remove the raw axis or the direction corrected by learned normalization, or rotate the raw edit in either direction. Retain native attention, routing, shared sigmoid and write gains. Freeze inverse RMS and final sigmoid at each matrix’s switched endpoint. Verify original logits, full column blocking and reversal.

The four bits 1, 2, 4 and 8 select FP64 for the shared down projection, residual write, final blend and vocabulary output respectively. Keep the model weights fixed. Use a native input cast before each native stage. Compute native projection on the original 4096-row grid, native vocabulary on the full head and high-precision vocabulary on the two relevant rows. Verify the score *change* at mask 15 from an independent reverse multiplication. Insert the measured intermediates by stepping through masks 15, 14, 12, 8 and 0. Split the last step by rounding both exact row scores from mask 8 to BF16. Average squared-error reductions over all 24 orders. These summaries depend on the casting convention.

For a forecast of the unchanged native response, use the switched mixed vector to compute both unrounded source scores. Add their separate transported changes, round each to BF16 and subtract the actual native starting gap. This forecast never uses the restored scores. Casting the actual restored dot products is a separate diagnostic. Compare each absolute error on the same inputs using the directional sign tests in the plan. Require p < 0.025 / 65536, all four blocks positive, both held-out panels and all four wordings. Match the source eligibility checks from 509. Report zero observed power as undefined. Use 10000 bootstrap draws over stems with all wordings grouped. The independent test verifies 12800 one-sided comparisons, panel measures and allocations. The viewer covers 80 combinations and never includes individual prompt records.

An auxiliary sensitivity analysis was defined while the forward run was still in progress. For the matching letter pair and last cue, cast mask 8 endpoints to FP32, retain the exponent and round to 5 through 23 explicit fraction bits using nearest-even. Choose the lowest width that passes the relative-error and sign criteria at that width and all greater widths on panel 1. Evaluate it unchanged on panel 2. Check seven bits against the actual BF16 endpoint disagreement count. This is a numerical simulation with no device performance claim.

## Readout transport

[Studies 509–512](experiments/cale/PIVOT_KIWI.md) ask how a change of one shared channel at layer 39 reaches a fixed letter contrast. Run these commands from `labs/circuit_library` with Python 3.12, NumPy, pytest, and Node for the optional viewer. The real forward runs additionally require PyTorch and the model environment from 505. The CPU fixtures inject large baseline offsets, a failed rotation on one wording and an interaction of three factors. The accelerator fixtures check the ideal forward write, reverse transfer and weights after reversal.

```sh
python -m pytest -q tests/test_cale_pivot_kiwi.py tests/test_cale_pivot_kiwi_report.py tests/test_cale_pivot_kiwi_pipeline.py tests/test_cale_pivot_kiwi_balance.py tests/test_cale_pivot_kiwi_donors.py
```

Start with the same original SOURCE, packed experts PACKED, tokenizer and 406 reference used for 505. Rerun in a private disposable checkout. Keep individual measurements local. The offline viewer has no external assets.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-509" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_kiwi_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_kiwi_gpu "$OUT/pivot-509" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-kiwi.json"
test ! -e "$dest/pivot-kiwi.html"
mkdir -p "$dest/pivot-509"
for j in 0 1 2; do
  file="pivot-509/kiwi-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_kiwi_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-kiwi.json"
python -m experiments.cale.pivot_kiwi_view > "$dest/pivot-kiwi.html"
python -m pytest -q tests/test_cale_pivot_kiwi*.py
node tests/test_cale_pivot_kiwi_view.cjs
python -m experiments.cale.pivot_kiwi_balance > "$OUT/balance.json"
python -m experiments.cale.pivot_kiwi_donors > "$OUT/donors.json"
```

Use the input manifest and readout plan frozen before the runs. The four panels have 96 stems each and two endings per stem. Require new middle, prefix and full unordered sets under the exclusions from 505 extended through 508. Suffixes can overlap older studies. Use all eight wording and cue settings per list. Exchange only incoming streams 0, 2 and 3 at the last token of layer 39, keeping attention fixed. On the host background replace just one shared product by its switched value, then restore the original. Test channels 129 and 116 separately on every prompt.

For each arm read the full shared down-projection column and the matching C−A or D−B decoder row difference. At its own switched source, multiply the row difference elementwise by the four-stream mean of normalization weight (1 + parameter), inverse RMS times write gain, and final sigmoid gate multiplied together. Include the shared scalar gate. Check the inner product with the column times the product change against a direct FP64 write. Compare it to the actual frozen BF16 response including all rounding. On the raw-axis cut and last cue, require relative RMS error at most 0.20 and sign agreement at least 0.85 in both endings and both panels for 116. Score 129 in parallel. Use the eight partial products to allocate predicted changes over all six introduction orders. These are arithmetic summaries.

Separately remove each component along the raw row difference, its correction by normalization alone or gate alone, the full direction, and the full direction borrowed from the next stem within worker at the same ending. Derive axes once on the unmodified switched source. Keep both endpoints on one detached weight matrix. Recompute a source for every change, including both orthogonal changes and both rotations of the residual displacement. Verify full column blocking, reversal and native logits. Compare original minus each cut and the five specified paired differences with their corresponding rotated-weight differences. Score the live, fixed and live minus fixed responses. Require all four wordings on both panels and all four blocks within each wording, as in 505. The independent test reconstructs all 184,320 one-sided comparisons and recalculates the raw prediction errors and allocations.

The optional descriptive split keeps both endings and all phrasings of each stem together. The foreign condition links consecutive stems within a worker. Its intervals and sign counts are descriptive because adjacent examples share direction inputs. For an extra sensitivity check defined during computation before any interventions were read, split the cycle into alternating recipient positions. This keeps the 48 directed pairs in each pass disjoint. Require both passes separately, four blocks of 12, with the same thresholds on each channel’s matching letter contrast. The 4,608 extra one-sided checks fit within the original budget. The offline viewer tests 120 settings against the computed report.

## Bounded channel replay

[Studies 505–508](experiments/cale/PIVOT_PEAR.md) test two layer 39 channel outputs at known positions on held-out AC and BD lists. Use Python 3.12, NumPy and pytest from `labs/circuit_library`. The CPU fixtures check both answer orientations, a deliberate single-wording failure, large baseline changes between weight variants and the separation of a letter preference from a response to the target.

```sh
python -m pytest -q tests/test_cale_pivot_pear.py tests/test_cale_pivot_pear_report.py tests/test_cale_pivot_pear_pipeline.py tests/test_cale_pivot_pear_balance.py
```

Start with the same original SOURCE, packed experts PACKED, tokenizer and 406 reference used for 501. Rerun in a private disposable checkout. Keep the products, pre-activations and row-level evidence local. The offline viewer has no external assets.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-505" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_pear_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_pear_gpu "$OUT/pivot-505" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-pear.json"
test ! -e "$dest/pivot-pear.html"
mkdir -p "$dest/pivot-505"
for j in 0 1 2; do
  file="pivot-505/pear-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_pear_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-pear.json"
python -m experiments.cale.pivot_pear_view > "$dest/pivot-pear.html"
python -m pytest -q tests/test_cale_pivot_pear*.py
node tests/test_cale_pivot_pear_view.cjs
python -m experiments.cale.pivot_pear_balance > "$OUT/balance.json"
```

Use four fresh 96-list panels with all exclusions applied through 504. Disclose historical overlap in unordered suffix sets. Keep attention and stream 1 fixed. Reuse the eight subsets of 0, 2 and 3 at the last token and the two origins from 501. Evaluate both preselected columns on every prompt. Subtract gate curvature at 129 or the cross term at 116. Reflect the realized change or clip the result to the observed interval. Separately interpolate one quarter, one half, three quarters or all the way from switched to native. Recompute scalar edits and exact branch identity on CPU. Require the reflected dose within 5% per worker and ending.

Edit the selected shared down-projection column using the normalized A minus C or B minus D decoder row difference. Compare deletion of this component to two equally long orthogonal changes. Check the realized lengths, cosine and remaining component against 5%. Restore each modified matrix and compare the original full vocabulary. Zeroing the complete column blocks all tested scalar edits. Never change the saved model.

For native restoration and both raw deletions, compare the live response to a replay with fixed source RMS and gate and a replay with updated RMS and fixed gate. Compute the response from the correct baseline for each weight matrix. Test the two adjacent differences as well. For weight sensitivity subtract the edited response from the original and use both absolute differences under weight rotations. For other tests rotate the residual displacement before the mixer and recompute the corresponding stages. Keep the original highest non-target fixed for one margin, recompute it for the other. Always read C−A and D−B in those orientations. Require all four wordings in both new panels, all four blocks with positive net sign balance, one-sided p < 0.025 / 262144, zero and both absolute controls. The independent audit reconstructs all 226,560 tails.

The optional paired decomposition reports half the sum and half the difference of the two prompt shifts with the list unchanged. These descriptive intervals resample lists with all their wordings together. The second component measures alignment only when the score axis matches the requested ending. Check 120 offline view settings against the measured aggregates.

## Two-origin deletions

[Studies 501–504](experiments/cale/PIVOT_LIME.md) isolate the gate nonlinearity and the product of different streams on two fresh panels per answer pair. Use Python 3.12 with NumPy and pytest. From `labs/circuit_library` run the plan checks and the synthetic end-to-end example.

```sh
python -m pytest -q tests/test_cale_pivot_lime.py tests/test_cale_pivot_lime_report.py tests/test_cale_pivot_lime_pipeline.py
```

Use a disposable local checkout with the Qwen4 environment, original source, tokenizer, reference tables and packed checkpoint described for 497. SOURCE and PACKED must be set to the same locations as for that replay. The input manifest binds both the previous specification and the independent split. The private vertices contain actual projection values. Keep them and the raw runs local.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-501" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_lime_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_lime_gpu "$OUT/pivot-501" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-lime.json"
test ! -e "$dest/pivot-lime.html"
mkdir -p "$dest/pivot-501"
for j in 0 1 2; do
  file="pivot-501/lime-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_lime_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-lime.json"
python -m experiments.cale.pivot_lime_view > "$dest/pivot-lime.html"
python -m pytest -q tests/test_cale_pivot_lime*.py
node tests/test_cale_pivot_lime_view.cjs
python -m experiments.cale.pivot_lime_range > "$OUT/range.json"
```

Keep the original final-token attention and stream 1 unchanged. Replay the eight submasks of 13 on the other streams. Use all eight previously frozen channels individually and channels 2 through 8 together. Take both the original and the exchanged state as the endpoint of an intervention. Derive singleton increments from the opposite vertex in each case. Audit the actual BF16 inputs and outputs. Evaluate the nonlinear split in FP64. Write the edited product at original precision. Reverse the realized change and check all vocabulary logits against the endpoint.

For f = SiLU, let A and B be the base gate and up projections plus their respective sums of singleton changes. Let S be the analogous additive prediction for the activated gate. With subscript J for the endpoint, delete one of the following at a time.

- Upstream interaction is f(a_J)b_J − f(A)B.
- Gate curvature is (f(A) − S)B.
- Cross-product interaction sums Δf_i Δb_j over the six ordered pairs with i different from j.
- Total interaction subtracts the additive prediction from the observed rounded product. Check closure against all three contributions plus the finite difference of rounding errors. The difference between the totals at the two origins equals the third-order inclusion-exclusion coefficient. This identity does not localize a cause by itself.

Use removed minus switched at the exchanged endpoint and original minus removed at the native endpoint. Restore the native product for the ordinary reference contrast. Apply both absolute rotation comparisons and the same geometry and eligibility rules as in 497. For curvature minus cross-product subtract the corresponding signed rotation effects before taking magnitudes. Require p < 0.025 / 262144 with positive sign balance in each of four blocks, on four wordings and two separate panels. Use both frozen and moving margins for a robust margin claim and both intervention directions for origin invariance. The independent audit rebuilds 152,064 tails and each control gate. The offline viewer tests 288 selections.

The optional range diagnostic was designed after the primary test. Separately for each single column, estimate the edited BF16 scalar from the saved gate, up and product values and compare its position to both original endpoints. Count when the actual frozen margin exceeds both measured baselines too. Re-express the pair margin with C or D always positive to check whether the intervention favors a letter on the opposite answer. Do not treat these diagnostics as another independent sample.

## Four-stream factorial

[Studies 497–500](experiments/cale/PIVOT_PLUM.md) trace the nonlinear interaction of layer 39 input streams in two frozen channel groups per letter pair. Use Python 3.12 from `labs/circuit_library`, NumPy and pytest. The synthetic test includes a counterexample in a single wording. GPU tests require the model environment.

```sh
python -m pytest -q tests/test_cale_pivot_plum.py tests/test_cale_pivot_plum_report.py tests/test_cale_pivot_plum_pipeline.py
```

Use the original Qwen4 checkpoint, tokenizer, lattice reference and packed experts described below. Keep SOURCE and PACKED set as for study 493. The group membership is fixed by the earlier screening result. The experiment reads no held-out outputs or exported weights to select channels. Recreate evidence in a separate local checkout. Keep worker data and rendered views local.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-497" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_plum_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_plum_gpu "$OUT/pivot-497" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-plum.json"
test ! -e "$dest/pivot-plum.html"
mkdir -p "$dest/pivot-497"
for j in 0 1 2; do
  file="pivot-497/plum-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_plum_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-plum.json"
python -m experiments.cale.pivot_plum_view > "$dest/pivot-plum.html"
python -m pytest -q tests/test_cale_pivot_plum*.py
node tests/test_cale_pivot_plum_view.cjs
python -m experiments.cale.pivot_plum_rivals > "$OUT/rivals.json"
```

For each of 384 new lists, test two endings and all eight cue and wording combinations. All 16 bit masks are evaluated with attention held at the host and only the selected shared channels changed. The first five letters exclude A through D. Require distinct unordered prefixes of five, complete sets of six and middle sets of four relative to the prior study history. Historical overlap of unordered suffix sets of five is allowed and counted in a test.

The FP64 branch starts from actual post-attention residuals and ends at the selected products. The BF16 replay must reproduce the live feature, operands and products for every mask. Use the same 4,096-row projection grid and evaluate the full-width activation before extracting the channel subset. Commit no weights or hidden states.

For each subset, score native minus switched. For serial replacements, set the chosen boundary to native plus the sum of the four single differences, round once to BF16, and compute the resulting score minus the jointly switched score. Use the original host rival in the fixed margin. For the ordinary margin, recompute the highest non-target score per condition. Keep both directions of rotation, grouping by worker and ending. Compare each signed effect to zero and both absolute controls, require the same direction on all four wordings and both panels with the preregistered threshold 0.025 / 131072. An adjacent difference only receives a zero test for diagnosis. The audit reconstructs all 106,496 one-sided tests and the geometry ratios. Exact decomposition by interaction order is descriptive. The offline viewer covers 64 settings.

The optional rival analysis is descriptive and post hoc. It counts when the other letter in the pair becomes the recorded highest non-target token. The change in its rank can matter even on a correct answer. Verify that the change in the competitor penalty exactly accounts for the difference between moving and frozen margins, separately at all eleven boundaries.

## Restoring two shared modules

[Studies 493–496](experiments/cale/PIVOT_OLIVE.md) measure exact full-vocabulary replay, then test the path from layer 39 inputs through individual product groups. Run the portable checks from `labs/circuit_library` with Python 3.12, NumPy and pytest.

```sh
python -m pytest -q tests/test_cale_pivot_olive.py tests/test_cale_pivot_olive_report.py tests/test_cale_pivot_olive_pipeline.py tests/test_cale_pivot_olive_context.py
```

For model measurements, first complete [the preceding screen](#shared-product-and-column-exchanges) and its [private export](#sub-operator-precision-check). Keep OUT set to the previous working directory, with PACKED and SOURCE unchanged. Use the same tokenizer, BF16 setup, safetensors writer and three GPUs. Each process checks the A/C file digest and compares its three matrices with the checkpoint. It selects B/D channels in a three-worker barrier using only the first 96 stems. A fresh B/D unit is saved and read back locally. Restart failed runs in a fresh directory with OUT reset to the previous run first. Keep all model artifacts, measurements and generated pages local.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
previous="$OUT/private"
OUT=$(mktemp -d)
mkdir "$OUT/pivot-493" "$OUT/private"
units="$OUT/private"
for j in 0 1 2; do
  cp "$previous/$j/unit.safetensors" "$units/ac-$j.safetensors"
done
python -m pytest -q tests/test_cale_pivot_olive_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_olive_gpu "$OUT/pivot-493" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-olive.json"
test ! -e "$dest/pivot-olive.html"
mkdir -p "$dest/pivot-493"
for j in 0 1 2; do
  file="pivot-493/olive-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_olive_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-olive.json"
python -m experiments.cale.pivot_olive_view > "$dest/pivot-olive.html"
python -m pytest -q tests/test_cale_pivot_olive*.py
node tests/test_cale_pivot_olive_view.cjs
python -m experiments.cale.pivot_olive_context > "$OUT/context.json"
```

Each module uses eight gate and up rows and eight output columns. The remaining expert has zeros at those locations. In each held-out frame, rerun the last layer with a joint projection after restoring the products, a BF16 sum of separate projections, and an omitted branch. Score exact equality for each sequence across all hidden states and every final-token logit. Also track top-one changes and the worst logit error. No test of generation from scratch is implied.

For causal tests, intervene only at the last token with the host bypass and non-target contributions held fixed. Compare opening the host subset from a peer product vector, restoring from a peer subset and restoring from zero. Single-stream tests hold the attention write fixed. The attention test exchanges its content and injection gain. Retain only product changes from the selected channels, then restore. The audit reconstructs 61,056 one-sided votes and gates. Require the same direction in both panels and all wordings, with the preregistered one-sided threshold 0.025 / 131072. Cross-module dominance requires the base effect to pass and exceed the other module’s absolute effect. The remaining seven channels are evaluated jointly.

The last command is an exploratory breakdown by how many letters from the opposite pair occur before the last letter. Each stem contributes four last-cue prompts per ending. This checks context sensitivity without changing the preregistered decision rules or interpreting differences across panels as randomized letter effects.

## Shared product and column exchanges

[Studies 489–492](experiments/cale/PIVOT_TEAK.md) freeze the channel search on 96 old A/C stems before scoring two new A/C panels and two new B/D panels. From `labs/circuit_library`, run the CPU checks with Python 3.12, NumPy and pytest.

```sh
python -m pytest -q tests/test_cale_pivot_teak.py tests/test_cale_pivot_teak_effects.py tests/test_cale_pivot_teak_pipeline.py
```

Use PACKED and SOURCE from the study 473 instructions with the original model, verified tokenizer, BF16 kernels and matching GPU arithmetic. Run three workers concurrently in one fresh directory. Each writes a separate rank file. The 300-second timeout at the barrier is for worker skew. Never reuse a partially written directory. The screen must reproduce the original native readouts bit for bit. The view tests use Node. Keep the generated files local.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-489" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_teak_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_teak_gpu "$OUT/pivot-489" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-teak.json"
test ! -e "$dest/pivot-teak.html"
mkdir -p "$dest/pivot-489"
for j in 0 1 2; do
  file="pivot-489/teak-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_teak_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-teak.json"
python -m experiments.cale.pivot_teak_view > "$dest/pivot-teak.html"
python -m pytest -q tests/test_cale_pivot_teak*.py
node tests/test_cale_pivot_teak_view.cjs
```

At the final token, take the peer's 512 products as the starting point and restore the host's products. The native background holds all other inputs on the host. The bridge background uses the direct sum input of the host with the other MLP values of the peer. On last-letter A/C prompts only, a third condition uses the peer projected toward the host on the axis tested in 485. Its direct input and target products come from this intervention, and its remaining MLP inputs stay on the peer.

Exchange either operand alone, both in the subset, and everything except the subset. Compare every edge to the two realized rotations at the same start. Test a detached matrix with zeroed columns and a separate one stripped of their A/C direction component. For each compare to two matrix rotations of the removed component. Recalculate both endpoints, verifying restoration and equivalence to zeroing gate or linear input rows on native prompts. The top eight must also beat an absolute matched effect for opening, completion and both weight transfer tests.

The audit regrades 109,728 signed comparisons from worker rows, recomputes eligibility and rotation checks and requires separate replication for every wording and panel. The viewer test checks all 432 allowed settings. The public synthetic integration test makes one B/D wording fail and checks that the failure propagates to the final decision.

### Sub-operator precision check

After the measurement, rerun just the copy/Reply prompts of the four confirmation panels for both cues. This reuses the same lists to test arithmetic. Never distribute the resulting safetensors or features. Each private module consists of the same eight gate rows, up rows and transposed down columns. The standalone script accepts only the features and this module. The comparison uses the full 512-column BF16 grid with 504 products set to zero. An output counts as exact only if every component matches.

```sh
python -m pytest -q tests/test_cale_pivot_teak_unit.py
mkdir "$dest/pivot-489/precision" "$dest/pivot-489/grids"
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_teak_replay prepare "$OUT/pivot-489" "$PACKED" "$SOURCE" "$OUT/private" "$j"
  base_dir="$OUT/private"
  unit="$base_dir/$j"
  for dev in cpu cuda; do
    device=cpu
    if test "$dev" = cuda; then device=cuda:0; fi
    CUDA_VISIBLE_DEVICES=$j python -I experiments/cale/pivot_teak_unit.py "$unit/unit.safetensors" "$unit/x.safetensors" "$unit/$dev.safetensors" --device "$device"
    python -m experiments.cale.pivot_teak_replay "$dev" "$unit" > "$dest/pivot-489/precision/$j-$dev.json"
  done
  CUDA_VISIBLE_DEVICES=$j python -m experiments.cale.pivot_teak_grid "$unit" > "$dest/pivot-489/grids/$j-grid.json"
done
python -m experiments.cale.pivot_teak_precision > "$dest/pivot-teak-precision.json"
python -m experiments.cale.pivot_teak_view > "$dest/pivot-teak.html"
node tests/test_cale_pivot_teak_view.cjs
```

Keep both stages on the checkpoint host. The three jobs in the second stage can run concurrently. Exact reproduction of a masked contribution does not establish independent task solving.

The CUDA grid check is post hoc. It repeats narrow computation, changes the batch dimension, pads the projection to 512 columns at its source indices, or places those eight columns first. The latter two variants also run on the 4096-row grid. The saved parameter count is unchanged. Padding changes runtime cost. Compare the stages separately and report exceptions to exact recovery.

## Expert contributions and output weights

[Studies 485–488](experiments/cale/PIVOT_PALM.md) reuse the first 96 lists of study 481 for selection only. Confirmation uses two disjoint sets of 96 previously unused lists from the same capacity search. From `labs/circuit_library`, run Python 3.12 with NumPy and pytest.

```sh
python -m pytest -q tests/test_cale_pivot_palm.py tests/test_cale_pivot_palm_effects.py
```

The selection ranks the signed sum of routed output changes on the normalized A minus C readout direction. Each worker emits one screening record via atomic rename. Run all three workers concurrently with a fresh common output directory. Their barrier times out after 300 seconds of skew. Do not reuse a directory after a failure. Set PACKED and SOURCE as in study 473. Use the same verified model, dtype and GPU arithmetic. The four original endpoints on the screen must match stored digests from study 481 exactly. The model environment needs PyTorch and the report view test needs Node.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-485" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_palm_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_palm_gpu "$OUT/pivot-485" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-palm.json"
test ! -e "$dest/pivot-palm.html"
mkdir -p "$dest/pivot-485"
for j in 0 1 2; do
  file="pivot-485/palm-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_palm_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-palm.json"
python -m experiments.cale.pivot_palm_view > "$dest/pivot-palm.html"
python -m pytest -q tests/test_cale_pivot_palm*.py
node tests/test_cale_pivot_palm_view.cjs
```

The input and output geometry checks pool across stems within each worker and ending separately. All 32 MLP combinations are evaluated at two direct inputs. For an edge, compare the realized change to both 90-degree rotations of equal length at the same start. For the five weight subsets, change only detached final-position BF16 output projections. Subtract each edited transfer from its unedited counterpart. Separately test endpoint losses and native behavior. Test wins, full-vocabulary margins and signed pair gaps, one vote per list. Do not treat the two directions or the four wordings as independent samples.

The independent audit checks 31,680 one-sided tests and explicitly enumerates 120 orders for the last-letter attribution. The view test exercises 240 settings. Those tests require locally generated measurements. Keep all worker rows, detailed report JSON and generated HTML local.

## Held-out additive readout

[Studies 481–484](experiments/cale/PIVOT_YEW.md) take the first 288 unused pairs from the 476 capacity draw. Only pair order is randomized. The input manifest commits to all three disjoint panels, the fixed 36-unit alternative and the registered comparisons. Run the CPU checks from `labs/circuit_library` with Python 3.12, NumPy and pytest.

```sh
python -m pytest -q tests/test_cale_pivot_yew.py tests/test_cale_pivot_yew_effects.py tests/test_cale_pivot_yew_misses.py
```

Intervene at the last position entering layer 39, leaving attention at its host value. Measure each path alone and both together. Compute the additive counterfactual over the entire vocabulary before top-k in float32, using both single-path logit vectors minus the initial logits. With host RMS and gate held fixed, evaluate the same states, then release one or both components. Use the unmodified readout for the paired sign tests. The reverse experiment uses the other endpoint's insertion and the original target. The two orientations are dependent. Test each group and wording separately. The matched rates in the report are descriptive and exclude unmatched bins.

### Rerun the 481 measurements

Use the same packed checkpoint in PACKED and verified source in SOURCE as study 473. Use a disposable checkout and the model environment for tokenizer checks. The shared CLI requires a folder argument but needs no new calibration files. Use three visible GPUs as below or run the workers in sequence on the same device. The worker verifies native and restored outputs, including the peer's entire logit vector.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-481" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_yew_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_yew_gpu "$OUT/pivot-481" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-yew.json"
test ! -e "$dest/pivot-yew.html"
mkdir -p "$dest/pivot-481"
for j in 0 1 2; do
  file="pivot-481/yew-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_yew_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-yew.json"
python -m experiments.cale.pivot_yew_view > "$dest/pivot-yew.html"
python -m pytest -q tests/test_cale_pivot_yew*.py
python -m experiments.cale.pivot_yew_misses
node tests/test_cale_pivot_yew_view.cjs
python - "$PACKED" <<'PY'
import json,sys
from experiments.cale import pivot_alder as al
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_yew as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=al.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((al.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(1):
    rows=p.pairs()
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(all_hashes[0]))==3
assert all_hashes[0]==json.loads((p.ROOT/"pivot-yew.json").read_bytes())["tokens"]
PY
```

The misses module is a post hoc diagnostic. It checks the disagreement partitions against the original aggregate counts and resamples by list, without further sign tests. The public CPU tests use synthetic examples. Regrading the 13,824 signed comparisons and checking all 192 settings of the offline viewer requires running the measurements locally. The three GPU helper tests require PyTorch. Keep the generated worker records, report JSON and HTML local.

## Reciprocal residual interventions

[Studies 477–480](experiments/cale/PIVOT_PINE.md) reuse all three 96-stem panels of 473. These are paired interventions on the same prompts. Do not count mirror endpoints as independent runs. Run from `labs/circuit_library` with Python 3.12, NumPy and pytest.

```sh
python -m pytest -q tests/test_cale_pivot_pine.py tests/test_cale_pivot_pine_effects.py tests/test_cale_pivot_pine_joint.py
```

The fixed AC direction comes from the earlier frozen calibration. At the last position decompose the difference entering layer 39 into its projection, the component of the MLP 38 write change orthogonal to that projection, and the remainder. Try all seven nonempty subsets. The imposed pulse additionally tests a constant 36 along the direction. Replay with native attention for insertion and changed attention for removal. Score the original target throughout, keeping strict wins and margins separate. Each signed effect must exceed zero and both rotations at both sites in every wording. The two leading panels must both pass. The third panel is diagnostic.

### Rerun the 477 measurements

Use a disposable checkout with the same packed model in PACKED and verified source in SOURCE as for 473. The shared CLI still takes a folder argument. This experiment uses no extra private decoder files. Run the three workers sequentially on a single GPU by setting the same device and removing the background launch and wait loop, or use three visible GPUs as below. The prior-match test additionally requires the local 473 results in this checkout. For portability, run the tokenizer checks with the model environment.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-477" "$OUT/private"
python -m pytest -q tests/test_cale_pivot_pine_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_pine_gpu "$OUT/pivot-477" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-pine.json"
test ! -e "$dest/pivot-pine.html"
mkdir -p "$dest/pivot-477"
for j in 0 1 2; do
  file="pivot-477/pine-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_pine_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-pine.json"
python -m experiments.cale.pivot_pine_view > "$dest/pivot-pine.html"
python -m pytest -q tests/test_cale_pivot_pine*.py
python -m experiments.cale.pivot_pine_joint
node tests/test_cale_pivot_pine_view.cjs
python - "$PACKED" <<'PY'
import json,sys
from experiments.cale import pivot_alder as al
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_pine as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=al.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((al.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(1):
    rows=p.pairs()
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(all_hashes[0]))==3
assert all_hashes[0]==json.loads((p.ROOT/"pivot-pine.json").read_bytes())["tokens"]
PY
```

The joint-only counts are a post hoc diagnostic on the same rows. They require that a win was originally present, disappeared in the paired state, and returned only when both branches received the projected change. This adds no signed tests. The GPU helper tests use PyTorch. The initial helper fixture had sixteen features and stopped before inference. The corrected fixture uses the model's four streams of 2,048 features. Checking all 63,360 sign comparisons and all 792 viewer settings requires locally generated measurements. Keep worker files, the derived JSON and HTML local.

## Pre-product crossings and live repairs

[Studies 473–476](experiments/cale/PIVOT_FIR.md) use two fresh 96-stem AC panels and replay the first 96 stems of 469 to check matched endpoints. Never count the replay as independent evidence. Every stem has four versions of the first and last query, with C and A endings in randomized order. All comparisons here use C endings.

Hold MLP 38 native during operand swaps. For each recipient and donor choose the clean SiLU and up outputs before adding changes. Cast each sum and then the product to BF16. Compare with a zero change at the same starting point. For the other experiment, allow MLP 38 to respond. In `zImJ`, I selects the input to the last residual sum and J selects the input to the MLP. A 1 bit restores the direct carry and a 2 bit restores the attention write with its gain. Keep all 16 combinations, including fully perturbed and fully restored endpoints. The four edge contributions average over all 24 orders, a descriptive decomposition. Require strict-win and margin improvements over controls separately in both new groups and each wording before claiming rescue. The opportunity diagnostic added after freezing does not relax any gate.

Use Python 3.12, NumPy and pytest for public checks from `labs/circuit_library`.

```sh
python -m pytest -q tests/test_cale_pivot_fir.py tests/test_cale_pivot_fir_effects.py tests/test_cale_pivot_fir_capacity.py tests/test_cale_pivot_fir_agreement.py
python -m experiments.cale.pivot_fir_capacity
```

### Rerun the 473 measurements

Prepare the private calibration as in study 453. Point PRIVATE to the folder holding the three files and PACKED and SOURCE to the verified checkpoints. The three jobs are independent and can also run sequentially. The example assumes the three intended GPUs are visible at indices 0 through 2.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-473" "$OUT/private"
for f in component.safetensors intervention.safetensors calibration.json; do
  cp "$PRIVATE/$f" "$OUT/private"
done
python -m pytest -q tests/test_cale_pivot_fir_gpu.py
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_fir_gpu "$OUT/pivot-473" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-fir.json"
test ! -e "$dest/pivot-fir.html"
mkdir -p "$dest/pivot-473"
for j in 0 1 2; do
  file="pivot-473/fir-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_fir_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-fir.json"
python -m experiments.cale.pivot_fir_view > "$dest/pivot-fir.html"
python -m experiments.cale.pivot_fir_agreement
python -m pytest -q tests/test_cale_pivot_fir*.py
node tests/test_cale_pivot_fir_view.cjs
python - "$PACKED" <<'PY'
import json,sys
from experiments.cale import pivot_alder as al
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_fir as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=al.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((al.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(1):
    rows=p.pairs()
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(all_hashes[0]))==3
assert all_hashes[0]==json.loads((p.ROOT/"pivot-fir.json").read_bytes())["tokens"]
PY
```

The corrected decoder check binds three named rows to the seven-row 453 calibration before loading model blocks. The original attempt stopped on a row-count mismatch before saving measurements. It contributed no estimates. The repeat run uses the same three token digests. The archived controls never alter the question set. A CPU-only checkout without PyTorch skips the three GPU helper tests. Testing all 78,432 signed comparisons requires locally produced measurements. With a complete local replay of 469 available, an additional test compares the repeated panel to the earlier raw records. Keep both sets of measurements and derived JSON and HTML files private.

## Matched changes across question cues

[Studies 469–472](experiments/cale/PIVOT_BEECH.md) fix channels 58 and 82 before generating any of the three disjoint 96-stem panels. Insert or restore their products, then transplant their change between first- and last-letter questions on the same list. Also transfer the signed input dose from one question to the other. Confirm both standard panels independently, and report the panel with both B and D separately.

### What the public copy includes

This extension publishes the method, aggregate findings, synthetic input manifest and tests. The three worker files and their derived JSON and browser output stay local. An independent full replay requires the verified model and the frozen calibration from 453. With only Python 3.12, NumPy and pytest, run the manifest, pair and synthetic comparison tests from `labs/circuit_library`.

```sh
python -m pytest -q tests/test_cale_pivot_beech.py tests/test_cale_pivot_beech_effects.py
```

### Full Qwen4 rerun

Prepare the private calibration as in study 453. Point PRIVATE to the folder holding the three files and PACKED and SOURCE to the verified checkpoints. The three jobs are independent and can also run sequentially. The example assumes the three intended GPUs are visible at indices 0 through 2.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-469" "$OUT/private"
for f in component.safetensors intervention.safetensors calibration.json; do
  cp "$PRIVATE/$f" "$OUT/private"
done
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_beech_gpu "$OUT/pivot-469" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-beech.json"
test ! -e "$dest/pivot-beech.html"
mkdir -p "$dest/pivot-469"
for j in 0 1 2; do
  file="pivot-469/beech-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_beech_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-beech.json"
python -m experiments.cale.pivot_beech_view > "$dest/pivot-beech.html"
python -m pytest -q tests/test_cale_pivot_beech*.py
node tests/test_cale_pivot_beech_view.cjs
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_beech as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=p.old.old.old.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.old.old.old.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(1):
    rows=p.pairs()
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(h for z in all_hashes for h in z))==3
assert all_hashes[0]==json.loads((p.ROOT/"pivot-beech.json").read_bytes())["tokens"]
PY
```

The reader checks all 45,888 paired sign tests against archived logits locally. The score vectors store four letter scores, the first letter score, IDs and scores of the two leading non-C items and three edited C scores. Keep all raw measurements and the generated JSON and HTML on the local host. A positive value for S means greater sensitivity to the frozen C edit. The original decoder metrics use the unmodified C logit. Results of the full propagation repair use a different background from isolated insertion.

## Product channels and paired transpositions

[Studies 465–468](experiments/cale/PIVOT_JUNIPER.md) use independent selection and confirmation groups with 96 stems each. The third panel exchanges the last two letters of the same 96 confirmation C lists. The discovery step takes only the first eight frames of each worker. The nine candidate sets must match the selection digest in every confirmation frame.

### What the public copy includes

This extension publishes the method, aggregate findings, synthetic input manifest and tests. The three worker files and their derived JSON and browser output stay local. An independent full replay requires the verified model and the frozen calibration from 453. With only Python 3.12, NumPy and pytest, run the manifest, pair and synthetic comparison tests from `labs/circuit_library`.

```sh
python -m pytest -q tests/test_cale_pivot_juniper.py tests/test_cale_pivot_juniper_effects.py
```

### Full Qwen4 rerun

Prepare the private calibration as in study 453. Point PRIVATE to the folder holding the three files and PACKED and SOURCE to the verified checkpoints. Use a fresh shared synchronization directory and three concurrent workers, one per GPU. Do not reuse old screen files. After the eight discovery frames each worker waits up to 900 seconds for the others. The example assumes the three intended GPUs are visible at indices 0 through 2.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-465" "$OUT/private"
for f in component.safetensors intervention.safetensors calibration.json; do
  cp "$PRIVATE/$f" "$OUT/private/"
done
pids=""
for j in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$j python -um experiments.cale.pivot_juniper_gpu "$OUT/pivot-465" "$PACKED" "$SOURCE" "$OUT/private" "$j" &
  pids="$pids $!"
done
rc=0
for pid in $pids; do wait "$pid" || rc=1; done
test "$rc" = 0
# Use a disposable checkout for locally generated measurement files.
dest=experiments/cale
test ! -e "$dest/pivot-juniper.json"
test ! -e "$dest/pivot-juniper.html"
mkdir -p "$dest/pivot-465"
for j in 0 1 2; do
  file="pivot-465/juniper-$j.json"
  test ! -e "$dest/$file"
  cp "$OUT/$file" "$dest/$file"
done
export VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_juniper_report > "$OUT/replay.json"
cp "$OUT/replay.json" "$dest/pivot-juniper.json"
python -m experiments.cale.pivot_juniper_view > "$dest/pivot-juniper.html"
python -m pytest -q tests/test_cale_pivot_juniper*.py
node tests/test_cale_pivot_juniper_view.cjs
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_juniper as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=p.old.old.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.old.old.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(1):
    rows=p.pairs()
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(h for z in all_hashes for h in z))==3
assert all_hashes[0]==json.loads((p.ROOT/"pivot-juniper.json").read_bytes())["tokens"]
PY
```

The channel score columns are the C logit with original, protected, positive rotation and negative rotation decoder rows. Each screen record has two sums per channel over 32 C examples. The order test records A to Z logits and the two leading vocabulary IDs and scores at the original row. Only C can change under the decoder edits. The rotated write tests are required for isolated insertions. The removal background contains all transferred products and the native outer gate.

## Direct and attention inputs to the last MLP

[Studies 461–464](experiments/cale/PIVOT_LARCH.md) use 96 new middles for the paired AC panels and a separate 96 for BD. Keep samples distinct and count one observation per stem for each wording. Only C or D endings enter the signed tests. The three workers interleave rows by stem index modulo three.

### CPU audit and interactive report

From `labs/circuit_library` with Python 3.12, NumPy, pytest and Node.js, reconstruct the manifest, 32,256 comparisons and the offline explorer. PyTorch and safetensors are needed for two additional tensor tests. Use the same numerical environment as the previous study for exact file comparisons.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
import json,sys,pytest
from pathlib import Path
from experiments.cale import pivot_larch as p, pivot_larch_report as r, pivot_larch_view as v
def compare(name,data):
    f=Path(sys.argv[1])/name
    f.write_text(data if name.endswith(".html") else json.dumps(data,indent=2,allow_nan=False)+"\n")
    if f.read_bytes()!=(p.ROOT/name).read_bytes():
        raise RuntimeError(name)
    print(name,"matched",flush=True)
compare("pivot-larch-inputs.json",p.spec())
compare("pivot-larch.json",r.main())
compare("pivot-larch.html",v.build())
raise SystemExit(pytest.main(["-q",*sorted(map(str,Path("tests").glob("test_cale_pivot_larch*.py")))]))
PY
node tests/test_cale_pivot_larch_view.cjs
```

### Full Qwen4 rerun

Recreate the frozen private calibration in study 453 below, then point PRIVATE to that directory. PACKED and SOURCE are the verified packed and original checkpoints used there. Use a new output directory. The run checks the restored weights, all non-C logits and the untouched prefix. A single GPU can run the workers sequentially.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-461"
for j in 0 1 2; do
  python -m experiments.cale.pivot_larch_gpu "$OUT/pivot-461" "$PACKED" "$SOURCE" "$PRIVATE" "$j"
  cmp "$OUT/pivot-461/larch-$j.json" "experiments/cale/pivot-461/larch-$j.json"
done
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_larch as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=p.old.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.old.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(1):
    rows=p.pairs()
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(h for z in all_hashes for h in z))==3
assert all_hashes[0]==json.loads((p.ROOT/"pivot-larch.json").read_bytes())["tokens"]
PY
```

Each edge score uses the 12 fields of study 457. In `zZ.mM`, Z selects the residual added to the MLP write. Within each two-bit code, bit 1 selects the changed carry and bit 2 selects the changed attention write including gain. M uses the low two bits for the MLP vector and the next two for its gain. Thus `z0.m5` selects a changed carry and native attention for both the vector and gain while leaving the final additive residual fixed. In `zZ.qQ.eE`, Q selects the expert donor and E uses bits 1, 2 and 4 for routed input, expert IDs with weights, and the gated shared output. Codes 0 and 7 are read from the matching M cells. The six q control rows rotate the MLP write difference at fixed native residual. The original readout archive also records the full layer 38 perturbation with and without the 404 clamp.

## Frozen C row and five downstream signals

[Studies 457–460](experiments/cale/PIVOT_ALDER.md) reuse the exact 453 edit. Block 0 has an ordinary AC panel and two scope controls on 96 new shared stems. Blocks 1–3 contribute 288 more AC stems each. Only the ordinary AC panel has 960 stems. Four wordings and two questions per list share stems. They never enter a paired test as independent observations.

### Replay the four input manifests, scores and explorer

Run from `labs/circuit_library` with Python 3.12, NumPy, pytest and Node.js. Two tensor tests also use PyTorch and safetensors. The CPU audit enumerates the 120 permutations separately and checks all 16,128 one-sided tests. Bootstrap intervals are descriptive and use joint stem draws across all four wordings. Use the same NumPy environment and single-threaded BLAS for byte comparisons.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
import json,sys,pytest
from pathlib import Path
from experiments.cale import pivot_alder as p, pivot_alder_report as r, pivot_alder_view as v
def compare(name,data):
    f=Path(sys.argv[1])/name
    f.write_text(data if name.endswith(".html") else json.dumps(data,indent=2,allow_nan=False)+"\n")
    if f.read_bytes()!=(p.ROOT/name).read_bytes():
        raise RuntimeError(name)
    print(name,"matched",flush=True)
for b,key in enumerate(p.KEYS):
    compare(f"pivot-{key}-inputs.json",p.spec(b))
compare("pivot-alder.json",r.main())
compare("pivot-alder.html",v.build())
raise SystemExit(pytest.main(["-q",*sorted(map(str,Path("tests").glob("test_cale_pivot_alder*.py")))]))
PY
node tests/test_cale_pivot_alder_view.cjs
```

### Recreate the four GPU blocks

First reproduce the private calibration below for study 453. Keep the environment variables PACKED, SOURCE and PRIVATE pointing to the packed checkpoint, original checkpoint and regenerated private calibration directory. Each worker can run sequentially. The script checks the calibration hash before each run.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
for b in 1 2 3 0; do
  group=pivot-$((457+b))
  mkdir "$OUT/$group"
  for j in 0 1 2; do
    if [ "$b" = 0 ]; then
      key=alder
      python -m experiments.cale.pivot_alder_gpu "$OUT/$group" "$PACKED" "$SOURCE" "$PRIVATE" "$j"
    else
      key=alder$b
      python -m experiments.cale.pivot_alder_extend "$OUT/$group" "$PACKED" "$SOURCE" "$PRIVATE" "$j" "$b"
    fi
    cmp "$OUT/$group/$key-$j.json" "experiments/cale/$group/$key-$j.json"
  done
done
```

The original readout records use the 453 format. The block 0 factor grids store A, B, C, D, the first letter, the best two non-C token IDs, their scores, then the C scores after protected, plus and minus edits. Only C can change. We check each full vocabulary vector and undo on the GPU. Bits 1, 2 and 4 of the bit mask switch the layer 38 carry, gated shared output, and routed output with the common gain. Bits 8 and 16 replace the two layer 39 writes with those from the clamped state. The recomputed grid uses the first three bits with layer 39 rerun. Its ninth entry transfers only the 404 product into the native state.

Reconstruct the token hashes with the original tokenizer.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_alder as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
all_hashes=[]
for b in range(4):
    rows=p.layout(b)
    digests=[]
    for j in range(3):
        sets=[]
        for group in range(3):
            batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
            assert len(batch)==64 and all(len(item)==8 for item in batch)
            for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
                assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
            sets.extend([list(x)for x in zip(*batch,strict=True)])
        digests.append(lab_plan.digest(sets))
    all_hashes.append(digests)
    print("block",b,digests)
assert len(set(h for z in all_hashes for h in z))==12
assert all_hashes==[entry["tokens"] for entry in json.loads((p.ROOT/"pivot-alder.json").read_bytes())["meta"]]
PY
```

## Protected decoder intervention and stream confirmation

[Studies 453–456](experiments/cale/PIVOT_OAK.md) hold out 96 new stems for the previously exploratory stream pair. The same C output row and its stored inverse change are used for every item. All layers through the last hidden state keep their original model parameters. Only the last-token readout is scored. The perturbations, clamping and stream swaps are controlled diagnostics.

### Reconstruct from archived scores

Run in `labs/circuit_library` using NumPy, Pytest and Node.js. Three tensor tests additionally require PyTorch and safetensors. The grid records A, B, C, D, first letter, then full-vocabulary top two IDs and their scores. Ties do not count as strict wins. Worker indices alternate by stem modulo three. Endpoint order within each stem is randomized and reversed during analysis when necessary.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
import json,sys,pytest
from pathlib import Path
from experiments.cale import pivot_oak as p, pivot_oak_report as r, pivot_oak_view as v
for name,data in (("pivot-oak-inputs.json",p.spec()),("pivot-oak.json",r.main()),("pivot-oak.html",v.build())):
    f=Path(sys.argv[1])/name
    f.write_text(data if name.endswith(".html") else json.dumps(data,indent=2,allow_nan=False)+"\n")
    if f.read_bytes()!=(p.ROOT/name).read_bytes():
        raise RuntimeError(name)
    print(name,"matched",flush=True)
raise SystemExit(pytest.main(["-q",*sorted(map(str,Path("tests").glob("test_cale_pivot_oak*.py")))]))
PY
node tests/test_cale_pivot_oak_view.cjs
```

### Recreate the calibration and evaluation on Qwen4

Start with the verified PACKED and SOURCE directories from 433. The experiment uses the exact checkpoint, device type and numerical environment of 449. Keep intermediate tensors private. Each loop below can run serially on one GPU. Do not reuse the output directory. Capture checks the full original scores and the compact direct endpoint against the archived reference on all 4,608 earlier prompts.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/private" "$OUT/pivot-449" "$OUT/pivot-453"
for j in 0 1 2; do
  python -m experiments.cale.pivot_oak_capture "$OUT/pivot-449" "$PACKED" "$SOURCE" "$OUT/private" "$j"
done
python -m experiments.cale.pivot_oak_fit "$OUT/private"
python - "$OUT/private/calibration.json" <<'PY'
from pathlib import Path
import hashlib,sys
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()=="46929c8acaff2583789d038fb93e692eaa85328499dfb3f47abd1ecd7f032c26"
PY
for j in 0 1 2; do
  python -m experiments.cale.pivot_oak_gpu "$OUT/pivot-453" "$PACKED" "$SOURCE" "$OUT/private" "$j"
  cmp "$OUT/pivot-453/oak-$j.json" "experiments/cale/pivot-453/oak-$j.json"
done
```

The two readout files in the private directory store the edited rows in BF16 and the differences needed for recovery in FP32. The public records contain digests and geometry, without the tensors. A successful restoration must reproduce each full logit vector exactly. The CPU audit also checks restoration and compares independently reconstructed effects, counts and 5,088 tests against the archived report.

Verify the new token sequence separately against the archived worker hashes.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_oak as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-oak.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Individual letters and the final projection

[Studies 449–452](experiments/cale/PIVOT_ASPEN.md) test the effect on the individual A and C logits, the effect on their difference and the sensitivity to the two decoder rows. The ordinary A/C and B/D lists share each five-letter prefix. Their four endings are aligned within each worker. For parallel and cross interventions the donors differ by XOR 1 and 3 on the zero-based uppercase IDs. The B/D-starting A/C panel uses only within-panel donors.

The full records contain 26 uppercase scores and two top IDs and scores in that order. The compact grids store A, B, C, D, the first list item and the same full-vocabulary top two. The 16-cell grid recomputes the entire mixer, with residual stream j selected by bit j. In the 64-cell grid bits 4 and 5 additionally select normalization and gates. Both grids keep layer 39 writes at the origin. Head edits use only the channel column and fixed mixer scale. The raw files contain scores and diagnostics, with no model weights. Independent tests enumerate the 24 and 720 replacement orders and replay 12,528 paired sign tests. The same-item stream and row overlap analysis in `test_cale_pivot_aspen_join.py` is post hoc and descriptive.

### Replay on CPU

Run in `labs/circuit_library` with NumPy, Pytest and Node.js. Two tensor checks use PyTorch.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
import json,sys,pytest
from pathlib import Path
from experiments.cale import pivot_aspen as p, pivot_aspen_report as r, pivot_aspen_view as v
for name,data in (("pivot-aspen-inputs.json",p.spec()),("pivot-aspen.json",r.main()),("pivot-aspen.html",v.build())):
    f=Path(sys.argv[1])/name
    f.write_text(data if name.endswith(".html") else json.dumps(data,indent=2,allow_nan=False)+"\n")
    if f.read_bytes()!=(p.ROOT/name).read_bytes():
        raise RuntimeError(name)
    print(name,"matched",flush=True)
raise SystemExit(pytest.main(["-q",*sorted(map(str,Path("tests").glob("test_cale_pivot_aspen*.py")))]))
PY
node tests/test_cale_pivot_aspen_view.cjs
```

### Recompute on Qwen4

Use the verified PACKED and SOURCE directories from 433 and the archived preceding diagnostics. Three jobs can run in sequence on one GPU. Compare the full report, including its raw file digests, on identical hardware and software.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/scratch" "$OUT/pivot-449"
cp -R experiments/cale/pivot-406 "$OUT/"
for name in ledger lattice filament-calibration spruce birch aspen-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for j in 0 1 2; do
  python - "$OUT" "$PACKED" "$SOURCE" "$j" <<'PY'
from pathlib import Path
import sys,torch
from experiments.cale import pivot_aspen_gpu as m
root,packed,source=map(Path,sys.argv[1:4])
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/"pivot-449",packed,source,root/"scratch",int(sys.argv[4]))
PY
done
python - "$OUT" <<'PY'
from pathlib import Path
from experiments.cale import pivot_aspen_report as r
import json,sys
root=Path(sys.argv[1])
with (root/"pivot-aspen.json").open("x") as stream:
    print(json.dumps(r.main(root),indent=2,allow_nan=False),file=stream)
PY
cmp "$OUT/pivot-aspen.json" experiments/cale/pivot-aspen.json
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_aspen as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-aspen.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Signed values and paths to the final decision

[Studies 445–448](experiments/cale/PIVOT_MAPLE.md) share a fresh 96-background panel. Study 445 intervenes on the product at shared MLP38 channel 404 with either the genuine output column or a matched perpendicular column. Study 446 separates a conditional 16-mask recomputation (attention, routed, gated shared, gain) from 32 exchanges of already evaluated messages (residual, attention, routed, gated shared, gain). Bit 0 is the first listed term. The reference for conditional masks is clean, whereas the 32 masks start from the swapped state with channel 404 held at its original value. Study 447 shifts the final mixed vector before the vocabulary head, applying the same offset to both members of a pair of interventions. This is an answer-aware diagnostic. Scores follow the layout in study 433. The independent audit in 448 enumerates the orders of replacement and rebuilds 6,768 exact paired tests from the three raw files. The same-prompt overlap analysis in `test_cale_pivot_maple_join.py` is descriptive and post hoc.

### Replay on CPU

Run in `labs/circuit_library` with NumPy, Pytest and Node.js. Two tensor checks use PyTorch.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
import json,sys,pytest
from pathlib import Path
from experiments.cale import pivot_maple as p, pivot_maple_report as r, pivot_maple_view as v
for name,data in (("pivot-maple-inputs.json",p.spec()),("pivot-maple.json",r.main()),("pivot-maple.html",v.build())):
    f=Path(sys.argv[1])/name
    f.write_text(data if name.endswith(".html") else json.dumps(data,indent=2,allow_nan=False)+"\n")
    if f.read_bytes()!=(p.ROOT/name).read_bytes():
        raise RuntimeError(name)
    print(name,"matched",flush=True)
raise SystemExit(pytest.main(["-q",*sorted(map(str,Path("tests").glob("test_cale_pivot_maple*.py")))]))
PY
node tests/test_cale_pivot_maple_view.cjs
```

### Recompute on Qwen4

Use the verified PACKED and SOURCE directories from 433 and the archived preceding diagnostics. Three jobs can run in sequence on one GPU. Compare the full report, including its raw file digests, on identical hardware and software.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/scratch" "$OUT/pivot-445"
cp -R experiments/cale/pivot-406 "$OUT/"
for name in ledger lattice filament-calibration spruce birch maple-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for j in 0 1 2; do
  python - "$OUT" "$PACKED" "$SOURCE" "$j" <<'PY'
from pathlib import Path
import sys,torch
from experiments.cale import pivot_maple_gpu as m
root,packed,source=map(Path,sys.argv[1:4])
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/"pivot-445",packed,source,root/"scratch",int(sys.argv[4]))
PY
done
python - "$OUT" <<'PY'
from pathlib import Path
from experiments.cale import pivot_maple_report as r
import json,sys
root=Path(sys.argv[1])
with (root/"pivot-maple.json").open("x") as stream:
    print(json.dumps(r.main(root),indent=2,allow_nan=False),file=stream)
PY
cmp "$OUT/pivot-maple.json" experiments/cale/pivot-maple.json
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_maple as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-maple.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Gate and up projections, the seven other channels and layer 39

[Studies 440–444](experiments/cale/PIVOT_WILLOW.md) use the archived 437 backgrounds to estimate two fixed input-row increments for the shared MLP38. The estimate uses the 768 last-item prompts with A and C endings. One direction is projected off the span of the original inputs before calibration. An additional control uses both signs of a perpendicular vector. All weight changes apply at the final token in memory only. The new panel of 96 distinct backgrounds is common to studies 441–444. Four score records per intervention give both layer-39 writes held, attention alone live, MLP alone live and both live, in this order. Scores follow the seven-field layout of 433.

### Rebuild on CPU

Run in `labs/circuit_library` with NumPy, Pytest and Node.js. Three more tests use PyTorch. The audit independently reconstructs 12,448 paired sign tests. The within-prompt cross-tabulation in `test_cale_pivot_willow_join.py` is a post hoc analysis of initially correct C answers whose up projection turned negative. The archived inputs are synthetic. The calibration report contains row increments and diagnostics, with no model weights. Use the same CPU, BLAS and NumPy environment for strict byte comparisons. The SVD result is rounded to eight decimal places before transfer.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
out=Path(sys.argv[1])
for name in ("birch","willow"):
    plan=import_module("experiments.cale.pivot_"+name)
    report=import_module("experiments.cale.pivot_"+name+"_report")
    for suffix,value in (("-inputs.json",plan.spec()),(".json",report.main())):
        dest=out/("pivot-"+name+suffix)
        dest.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        if dest.read_bytes()!=(plan.ROOT/dest.name).read_bytes():
            raise RuntimeError(dest)
    print(name,"matched",flush=True)
PY
python -m experiments.cale.pivot_willow_view > "$OUT/pivot-willow.html"
cmp "$OUT/pivot-willow.html" experiments/cale/pivot-willow.html
node tests/test_cale_pivot_willow_view.cjs
python -m pytest -q tests/test_cale_pivot_birch*.py tests/test_cale_pivot_willow*.py
```

### Recompute with Qwen4

Use the same verified `PACKED` and `SOURCE` as in 433. Work on a temporary copy and keep the archived calibration inputs and previous scores. Stop if calibration cannot be reproduced byte-for-byte. For one GPU run the jobs sequentially. Keep the checkout and temporary directory on a filesystem with room for the JSON results.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/scratch"
cp -R experiments/cale/pivot-406 experiments/cale/pivot-437 "$OUT/"
for name in ledger lattice filament-calibration spruce hazel birch-inputs willow-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for stage in 440 441; do
  if test "$stage" = 440; then name=birch; else name=willow; fi
  mkdir "$OUT/pivot-$stage"
  for j in 0 1 2; do
    python - "$OUT" "$PACKED" "$SOURCE" "$j" "$name" "$stage" <<'PY'
from pathlib import Path
from importlib import import_module
import sys,torch
root,packed,source=map(Path,sys.argv[1:4])
m=import_module("experiments.cale.pivot_"+sys.argv[5]+"_gpu")
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/("pivot-"+sys.argv[6]),packed,source,root/"scratch",int(sys.argv[4]))
PY
  done
  python - "$OUT" "$name" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
root,name=Path(sys.argv[1]),sys.argv[2]
r=import_module("experiments.cale.pivot_"+name+"_report")
with (root/("pivot-"+name+".json")).open("x") as stream:
    print(json.dumps(r.main(root),indent=2,allow_nan=False),file=stream)
PY
  cmp "$OUT/pivot-$name.json" "experiments/cale/pivot-$name.json"
done
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_willow as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-willow.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Shared MLP38 channels and projection weights

[Studies 436–439](experiments/cale/PIVOT_HAZEL.md) use two panels. Study 436 replays 433, ranking each channel by the loss in C relative to A on 384 C endings when that one product reverts to its original value. The later studies share one new panel with 96 distinct backgrounds. Provenance includes both manifests and the hash of the frozen assignment. The down matrix is changed only in memory for a single projection at the last token. The original weights are checked after each restoration. No weights are shipped.

### Rebuild on CPU

Run in `labs/circuit_library`. The script checks both manifests, both reports, the offline HTML and 540 views. The separate sign audit reads the compact scores directly and checks 6,912 tests. Four tensor tests require the GPU environment's PyTorch dependencies. The suite can also run with CPU PyTorch.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
out=Path(sys.argv[1])
for name in ("spruce","hazel"):
    plan=import_module("experiments.cale.pivot_"+name)
    report=import_module("experiments.cale.pivot_"+name+"_report")
    for suffix,value in (("-inputs.json",plan.spec()),(".json",report.main())):
        dest=out/("pivot-"+name+suffix)
        dest.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        if dest.read_bytes()!=(plan.ROOT/dest.name).read_bytes():
            raise RuntimeError(dest)
    print(name,"matched",flush=True)
PY
python -m experiments.cale.pivot_hazel_view > "$OUT/pivot-hazel.html"
cmp "$OUT/pivot-hazel.html" experiments/cale/pivot-hazel.html
node tests/test_cale_pivot_hazel_view.cjs
python -m pytest -q tests/test_cale_pivot_spruce*.py tests/test_cale_pivot_hazel*.py
```

### Recompute with Qwen4

Use the same verified `PACKED` and `SOURCE` as in 433. Work on a temporary copy and keep the archived calibration inputs and previous scores. Stop if calibration cannot be reproduced byte-for-byte. For one GPU run the jobs sequentially. Keep the checkout and temporary directory on a filesystem with room for the JSON results.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/scratch"
cp -R experiments/cale/pivot-406 experiments/cale/pivot-433 "$OUT/"
for name in ledger lattice filament-calibration grove spruce-inputs hazel-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for stage in 436 437; do
  if test "$stage" = 436; then name=spruce; else name=hazel; fi
  mkdir "$OUT/pivot-$stage"
  for j in 0 1 2; do
    python - "$OUT" "$PACKED" "$SOURCE" "$j" "$name" "$stage" <<'PY'
from pathlib import Path
from importlib import import_module
import sys,torch
root,packed,source=map(Path,sys.argv[1:4])
m=import_module("experiments.cale.pivot_"+sys.argv[5]+"_gpu")
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/("pivot-"+sys.argv[6]),packed,source,root/"scratch",int(sys.argv[4]))
PY
  done
  python - "$OUT" "$name" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
root,name=Path(sys.argv[1]),sys.argv[2]
r=import_module("experiments.cale.pivot_"+name+"_report")
with (root/("pivot-"+name+".json")).open("x") as stream:
    print(json.dumps(r.main(root),indent=2,allow_nan=False),file=stream)
PY
  cmp "$OUT/pivot-$name.json" "experiments/cale/pivot-$name.json"
done
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_hazel as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-hazel.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Crossed MLP38 components

[Studies 433–435](experiments/cale/PIVOT_GROVE.md) share 96 new matched backgrounds. Recompute the contribution of the last position at layer 38 using all 16 combinations of routed inputs, routing decisions, the shared branch and injection gains. Hold the two layer 39 contributions at their original values or recompute both. The score fields in each compact row are the left, right and first-item logits, the top two token IDs and their logits. Scores in a pair of arrays are ordered as held then live. Original correct selection requires a unique vocabulary winner.

### Replay the CPU report and interactive view

Run in `labs/circuit_library` with the CPU environment and Node.js. The independent audit checks all 9,024 paired tests from individual decisions and scores and enumerates all 24 orders of the factors. The three tensor tests need the PyTorch environment.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
out=Path(sys.argv[1])
for name in ("grove",):
    plan=import_module("experiments.cale.pivot_"+name)
    report=import_module("experiments.cale.pivot_"+name+"_report")
    for suffix,value in (("-inputs.json",plan.spec()),(".json",report.main())):
        dest=out/("pivot-"+name+suffix)
        dest.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        if dest.read_bytes()!=(plan.ROOT/dest.name).read_bytes():
            raise RuntimeError(dest)
    print(name,"matched",flush=True)
PY
python -m experiments.cale.pivot_grove_view > "$OUT/pivot-grove.html"
cmp "$OUT/pivot-grove.html" experiments/cale/pivot-grove.html
node tests/test_cale_pivot_grove_view.cjs
python -m pytest -q tests/test_cale_pivot_grove*.py
```

### Recompute with the checkpoint

Use the [packed model instructions](#head-selection-and-fresh-six-item-lists) with absolute `SOURCE` and `PACKED` paths. Expose one GPU and run each worker in sequence. Keep the published 414 calibration unchanged. Hardware and numerical libraries can affect exact byte comparisons.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-433" "$OUT/scratch"
cp -R experiments/cale/pivot-406 "$OUT/"
for name in ledger lattice filament-calibration grove-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for j in 0 1 2; do
  python - "$OUT" "$PACKED" "$SOURCE" "$j" <<'PY'
from pathlib import Path
from experiments.cale import pivot_grove_gpu as m
import sys,torch
root,packed,source=map(Path,sys.argv[1:4])
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/"pivot-433",packed,source,root/"scratch",int(sys.argv[4]))
PY
done
python - "$OUT" <<'PY'
from pathlib import Path
from experiments.cale import pivot_grove_report as r
import json,sys
root=Path(sys.argv[1])
with (root/"pivot-grove.json").open("x") as stream:
    print(json.dumps(r.main(root),indent=2,allow_nan=False),file=stream)
PY
cmp "$OUT/pivot-grove.json" experiments/cale/pivot-grove.json
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_grove as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-grove.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Matched contexts and directional path effects

[Studies 430–432](experiments/cale/PIVOT_ELM.md) reuse the 414 axes and 426 readout with 96 fresh paired backgrounds. Study 430 evaluates the previously selected B/D readout. Studies 431 and 432 use A/C on the same backgrounds and change only the first letter in a second panel. All three analyses share inputs. Only the selected two-row edit enters the readout decision.

### Replay the CPU report and interactive view

Run in `labs/circuit_library` with the CPU environment and Node.js. The independent audit reconstructs all 6,648 paired tests from individual logits and decisions, including the six possible orders for opening the three later writes. The two tensor tests for the 427 worker and the one for 430 require the model environment.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
out=Path(sys.argv[1])
for name in ("elm",):
    plan=import_module("experiments.cale.pivot_"+name)
    report=import_module("experiments.cale.pivot_"+name+"_report")
    for suffix,value in (("-inputs.json",plan.spec()),(".json",report.main())):
        dest=out/("pivot-"+name+suffix)
        dest.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        if dest.read_bytes()!=(plan.ROOT/dest.name).read_bytes():
            raise RuntimeError(dest)
    print(name,"matched",flush=True)
PY
python -m experiments.cale.pivot_elm_view > "$OUT/pivot-elm.html"
cmp "$OUT/pivot-elm.html" experiments/cale/pivot-elm.html
node tests/test_cale_pivot_elm_view.cjs
python -m pytest -q tests/test_cale_pivot_flint*.py tests/test_cale_pivot_elm*.py
```

### Recompute with the checkpoint

Use the [packed model instructions](#head-selection-and-fresh-six-item-lists) with absolute `SOURCE` and `PACKED` paths. Expose one GPU and run each worker in sequence. Retain the published calibration bytes and keep the saved output rows private. Hardware and numerical libraries can affect exact byte comparisons.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-430" "$OUT/scratch"
cp -R experiments/cale/pivot-406 experiments/cale/pivot-426 "$OUT/"
for name in ledger lattice filament-calibration cedar elm-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for j in 0 1 2; do
  python - "$OUT" "$PACKED" "$SOURCE" "$j" <<'PY'
from pathlib import Path
from experiments.cale import pivot_elm_gpu as m
import sys,torch
root,packed,source=map(Path,sys.argv[1:4])
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/"pivot-430",packed,source,root/"scratch",int(sys.argv[4]))
PY
done
python - "$OUT" <<'PY'
from pathlib import Path
from experiments.cale import pivot_elm_report as r
import json,sys
root=Path(sys.argv[1])
with (root/"pivot-elm.json").open("x") as stream:
    print(json.dumps(r.main(root),indent=2,allow_nan=False),file=stream)
PY
cmp "$OUT/pivot-elm.json" experiments/cale/pivot-elm.json
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_elm as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-elm.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Per-item protection and joint readout

[Studies 426–429](experiments/cale/PIVOT_FLINT.md) test whether a readout that is stable on individual inputs can also reverse switches induced at layer 38. Study 426 uses the archived 418/419 sample for calibration. Studies 427–429 share a new sample of 96 list pairs for each of three letter pairs. Both cues and four wordings use those same lists.

### Reproduce the CPU results and viewer

Run in `labs/circuit_library` with the CPU environment and Node.js. The audits check the constrained solution directly against the synthetic BF16 states and recompute 7,272 paired tests from the held-out scores. Tensor checks also need the PyTorch environment.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
out=Path(sys.argv[1])
for name in ("cedar","flint"):
    plan=import_module("experiments.cale.pivot_"+name)
    report=import_module("experiments.cale.pivot_"+name+"_report")
    for suffix,value in (("-inputs.json",plan.spec()),(".json",report.main())):
        dest=out/("pivot-"+name+suffix)
        dest.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        if dest.read_bytes()!=(plan.ROOT/dest.name).read_bytes():
            raise RuntimeError(dest)
    print(name,"matched",flush=True)
PY
python -m experiments.cale.pivot_flint_view > "$OUT/pivot-flint.html"
cmp "$OUT/pivot-flint.html" experiments/cale/pivot-flint.html
node tests/test_cale_pivot_flint_view.cjs
python -m pytest -q tests/test_cale_pivot_cedar*.py tests/test_cale_pivot_flint*.py
```

### Recompute with the checkpoint

Follow the [packed model instructions](#head-selection-and-fresh-six-item-lists). Set absolute paths for `SOURCE` and `PACKED` and expose a single GPU with the CUDA device selector. This version runs workers in sequence. Keep the six saved vocabulary rows in the private scratch directory. The shared records contain synthetic activations, aggregate differences, diagnostics and scores. The calibration file fixes the input for the second run. Different hardware or numerical libraries can affect exact replay. For the CPU fit on another platform, compare the normalized vectors within numerical tolerance and retain the published calibration file when running the second stage.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-426" "$OUT/pivot-427" "$OUT/scratch"
cp -R experiments/cale/pivot-406 experiments/cale/pivot-418 experiments/cale/pivot-419 "$OUT/"
for name in ledger lattice filament-calibration cedar-inputs flint-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for stage in cedar flint; do
  for j in 0 1 2; do
    python - "$OUT" "$PACKED" "$SOURCE" "$j" "$stage" <<'PY'
from pathlib import Path
from importlib import import_module
import sys,torch
root,packed,source=map(Path,sys.argv[1:4])
m=import_module("experiments.cale.pivot_"+sys.argv[5]+"_gpu")
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/("pivot-426" if sys.argv[5]=="cedar" else "pivot-427"),packed,source,root/"scratch",int(sys.argv[4]))
PY
  done
  python - "$OUT" "$stage" <<'PY'
from pathlib import Path
from importlib import import_module
import sys,json
root=Path(sys.argv[1])
report=import_module("experiments.cale.pivot_"+sys.argv[2]+"_report")
f=root/("pivot-"+sys.argv[2]+".json")
with f.open("x") as stream:
    print(json.dumps(report.main(root),indent=2,allow_nan=False),file=stream)
PY
  cmp "$OUT/pivot-$stage.json" "experiments/cale/pivot-$stage.json"
done
```

Verify the held-out inputs separately using full prompts with exactly 64 tokens and six list positions.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_flint as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
encode=p.fit.r.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.fit.r.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-flint.json").read_bytes())["tokens"]
print("Matched all worker digests")
PY
```

## Protected readout and matched positions

[Studies 423–425](experiments/cale/PIVOT_LYRA.md) use the 421 prompts to construct fixed directions and one disjoint sample for both test studies. The original scoring code also works with the shared reader validator. All counts refer to the first answer token and exact wins against the full vocabulary.

### Reconstruct the results on CPU

From `labs/circuit_library` in the CPU environment with Node.js installed, run the commands below. They verify calibration, the held-out analysis, the viewer and the 421 regression. The independent tests recompute the protected directions with a reduced QR factorization and rebuild each paired test from scalar predictions. Install the same PyTorch dependencies as for sampling to run the tensor checks.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python - "$OUT" <<'PY'
from pathlib import Path
from importlib import import_module
import json,sys
out=Path(sys.argv[1])
for name in ("agate","lyra","parallax"):
    plan=import_module("experiments.cale.pivot_"+name)
    report=import_module("experiments.cale.pivot_"+name+"_report")
    for suffix,value in (("-inputs.json",plan.spec()),(".json",report.main())):
        dest=out/("pivot-"+name+suffix)
        dest.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        if dest.read_bytes()!=(plan.ROOT/dest.name).read_bytes():
            raise RuntimeError(dest)
    print(name,"matched",flush=True)
PY
python -m experiments.cale.pivot_lyra_view > "$OUT/pivot-lyra.html"
cmp "$OUT/pivot-lyra.html" experiments/cale/pivot-lyra.html
node tests/test_cale_pivot_lyra_view.cjs
python -m pytest -q tests/test_cale_pivot_agate*.py tests/test_cale_pivot_lyra*.py tests/test_cale_pivot_parallax*.py
```

### Rerun the checkpoint and the weight edits

Use the same [model and packed trunk](#head-selection-and-fresh-six-item-lists) as in 421. Use absolute paths for `SOURCE` and `PACKED`. Expose a single GPU with the CUDA device selector. The following commands launch one process per job and run jobs in order. Keep `scratch` private. It contains two vocabulary rows for restoration. Only calibration sums from synthetic prompts, score records and diagnostic statistics are shared. The 423 replay must match the full archived 421 predictions on all four required arms. Study 425 uses the same hidden states and output files as 424. Hardware and kernel differences can affect exact comparisons.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-423" "$OUT/pivot-424" "$OUT/scratch"
cp -R experiments/cale/pivot-406 experiments/cale/pivot-421 "$OUT/"
for name in ledger lattice filament-calibration parallax agate-inputs lyra-inputs; do
  cp "experiments/cale/pivot-$name.json" "$OUT/"
done
for stage in agate lyra; do
  for j in 0 1 2; do
    python - "$OUT" "$PACKED" "$SOURCE" "$j" "$stage" <<'PY'
from pathlib import Path
from importlib import import_module
import sys,torch
root,packed,source=map(Path,sys.argv[1:4])
m=import_module("experiments.cale.pivot_"+sys.argv[5]+"_gpu")
m.p.ROOT=m.g.iris.r.p.ROOT=m.g.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/("pivot-423" if sys.argv[5]=="agate" else "pivot-424"),packed,source,root/"scratch",int(sys.argv[4]))
PY
  done
  python - "$OUT" "$stage" <<'PY'
from pathlib import Path
from importlib import import_module
import sys,json
root=Path(sys.argv[1])
report=import_module("experiments.cale.pivot_"+sys.argv[2]+"_report")
f=root/("pivot-"+sys.argv[2]+".json")
with f.open("x") as stream:
    print(json.dumps(report.main(root),indent=2,allow_nan=False),file=stream)
PY
  cmp "$OUT/pivot-$stage.json" "experiments/cale/pivot-$stage.json"
done
```

The following optional check reconstructs the held-out worker digests using complete prompts. It also verifies exclusion of the older item sets.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_lyra as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
old,f,middle=p.history()
assert all(frozenset(w[1:5]) not in middle for pair in rows for w in pair)
assert all(frozenset(w) not in f and frozenset(w[:-1]) not in old and frozenset(w[1:]) not in old for pair in rows for w in pair)
encode=p.ref.ref.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.ref.ref.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-lyra.json").read_bytes())["tokens"]
print("Independent templates matched")
PY
```

## Position crossover and anchored readout

[Studies 421–422](experiments/cale/PIVOT_PARALLAX.md) test the held-out B/D contrast on 96 groups of six letters. Both studies use the same three worker files. Each group contributes six lists with eight prompts per list. The crossed panel exchanges B and D between the endpoints and changes the question by one token on the same list. The original row edits and two perpendicular controls are measured on the GPU. The anchor and offset-only comparisons operate on their archived logits. They depend on the original output for each prompt.

### Replay the paired decisions

From `labs/circuit_library` use the CPU environment plus Node.js. The scalar audit independently checks the full-vocabulary winners, reader contrasts and 4,448 paired tests. The tensor tests require the GPU environment.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_parallax > "$OUT/pivot-parallax-inputs.json"
python -m experiments.cale.pivot_parallax_report > "$OUT/pivot-parallax.json"
python -m experiments.cale.pivot_parallax_view > "$OUT/pivot-parallax.html"
for f in "$OUT"/pivot-parallax*; do
  cmp "$f" "experiments/cale/$(basename "$f")"
done
node tests/test_cale_pivot_parallax_view.cjs
python -m pytest -q tests/test_cale_pivot_parallax*.py
```

### Recompute the paired lists

Use the same [checkpoint, packed trunk](#head-selection-and-fresh-six-item-lists) and GPU software as in 418. Set absolute `PACKED` and `SOURCE` paths. Expose one GPU for serial runs. Only the three JSON records in `pivot-421` are input to the new analysis. Keep scratch files private because they contain the two rows for restoration.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/pivot-421" "$OUT/scratch"
cp -R experiments/cale/pivot-406 experiments/cale/pivot-414 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-lattice.json "$OUT/"
cp experiments/cale/pivot-filament-calibration.json experiments/cale/pivot-parallax-inputs.json "$OUT/"
for j in 0 1 2; do
  python - "$OUT" "$PACKED" "$SOURCE" "$j" <<'PY'
import sys, torch
from pathlib import Path
from experiments.cale import pivot_parallax_gpu as m
root, packed, source=map(Path,sys.argv[1:4])
m.p.ROOT=m.iris.r.p.ROOT=m.base.g.port.p.ROOT=root
torch.set_num_threads(2)
m.run(root/"pivot-421",packed,source,root/"scratch",int(sys.argv[4]))
PY
done
python - "$OUT" > "$OUT/result.json" <<'PY'
import sys,json
from pathlib import Path
from experiments.cale import pivot_parallax_report as analysis
print(json.dumps(analysis.main(Path(sys.argv[1])),indent=2,allow_nan=False))
PY
cmp "$OUT/result.json" experiments/cale/pivot-parallax.json
```

Inspect raw differences if kernels or software versions differ. The runner checks route inputs and weights before reusing a common 40-token prefix. It validates one full batch in each order at every layer through 37, spot-checks the rest and falls back to exact evaluation on any prefix mismatch. The last two layers also check batch rotation and restoration.

Reconstruct the token hashes from complete chat templates and compare with the archive.

```sh
python - "$PACKED" <<'PY'
import json,sys
from pathlib import Path
from experiments.cale import preflight,lab_plan,pivot_parallax as p
t=preflight.check_tokenizer(Path(sys.argv[1]))
rows=p.pairs()
old,f=p.history()
assert all(frozenset(w) not in f and frozenset(w[:-1]) not in old and frozenset(w[1:]) not in old for pair in rows for w in pair)
encode=p.ref.arrow.ruler.phrase.anchor.prev.prev.prev.p.task.encode
tasks=tuple((p.ref.arrow.ruler.phrase.anchor.TASKS[0][0].replace("copy",v).replace("Reply",r),("first","last")) for v,r,c in p.FRAMES[::2])
digests=[]
for j in range(3):
    sets=[]
    for group in range(3):
        batch=[encode(t,w,tasks) for pair in rows[96*group+j:96*(group+1):3] for w in pair]
        assert len(batch)==64 and all(len(item)==8 for item in batch)
        for a,word in zip(batch,(w for pair in rows[96*group+j:96*(group+1):3] for w in pair),strict=True):
            assert all(len(q)==64 and q[40:56:3]==[ord(x)-33 for x in word] for q in a)
        sets.extend([list(x)for x in zip(*batch,strict=True)])
    digests.append(lab_plan.digest(sets))
assert digests==json.loads((p.ROOT/"pivot-parallax.json").read_bytes())["tokens"]
print("All three worker token sequences matched")
PY
```

## Restricted residual and vocabulary readout

[Studies 418–420](experiments/cale/PIVOT_RIBBON.md) share one new sample and the directions from 414. Run these steps in `labs/circuit_library` with the CPU dependencies and Node.js. The independent tests reconstruct all 8,712 paired comparisons from strict winners and raw letter scores.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_filament_fit > "$OUT/calibration.json"
cmp "$OUT/calibration.json" experiments/cale/pivot-filament-calibration.json
for name in ribbon iris beacon; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
python -m experiments.cale.pivot_ribbon_view > "$OUT/pivot-ribbon.html"
cmp "$OUT/pivot-ribbon.html" experiments/cale/pivot-ribbon.html
node tests/test_cale_pivot_ribbon_view.cjs
python -m pytest -q tests/test_cale_pivot_ribbon*.py tests/test_cale_pivot_iris*.py tests/test_cale_pivot_beacon*.py
```

The following descriptive cross-tabulation uses the original ending as the grouping variable. The columns count transfers with later layers recomputed, transfers with three writes fixed, their intersection, original answers recovered after the weight edit in that intersection, and the subset also correct with edited weights on the unmodified hidden state. These are post hoc counts.

```sh
python - <<'PY'
from experiments.cale import pivot_ribbon as r
from experiments.cale.pivot_strand_overlap import winner
from collections import Counter
import json
for i,panel in enumerate(r.PANELS):
    for letter in panel:
        counts = Counter()
        for j in range(3):
            batches = [json.loads((r.ROOT/f"pivot-{n}/{k}-{j}.json").read_bytes())
                       for n,k in [(418,"ribbon"),(419,"iris"),(420,"beacon")]]
            for t in range(8*i+1,8*i+8,2):
                a,b,c = [batch["rows"][t]["scores"] for batch in batches]
                for z,pair in enumerate(r.pairs()[96*i+j:96*(i+1):3]):
                    end = int(pair[0][-1] != letter)
                    row = 2*z+end
                    y = ord(letter)-33
                    other = ord(pair[1-end][-1])-33
                    if winner(a[r.NATIVE],row) != y:
                        counts["miss"] += 1
                        continue
                    src = winner(a["core"],row)==other
                    mix = winner(b["core.7"],row)==other
                    back = winner(c["erase.core.7"],row)==y
                    kept = winner(c["erase.native.clean"],row)==y
                    counts.update(src=src,mix=mix,both=src and mix,
                                  back=src and mix and back,
                                  stable=src and mix and back and kept)
        print(letter,dict(counts))
PY
```

### Recompute the three linked studies

Use the same [checkpoint and packed trunk](#head-selection-and-fresh-six-item-lists), kernels and GPU environment as for 414. Supply absolute `SOURCE` and `PACKED` paths, expose one GPU and rerun the tests above for tensor coverage. The script runs workers serially in separate processes. Each worker produces all three records. Keep the temporary scratch directories private. They contain the two original vocabulary rows used for restoration. No checkpoint file is modified. Compare raw scores and verdicts independently if another environment produces different bytes.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
OUT=$(mktemp -d)
cp -R experiments/cale/pivot-406 experiments/cale/pivot-414 "$OUT/"
cp experiments/cale/pivot-filament-calibration.json "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-lattice.json "$OUT/"
for name in ribbon iris beacon; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
from pathlib import Path
import json, subprocess, sys
from importlib import import_module
root,packed,source=map(Path,sys.argv[1:])
for n in range(418,421):
    (root/f"pivot-{n}").mkdir()
code="""
from pathlib import Path
import sys,torch
from experiments.cale import pivot_beacon_gpu as m
m.p.ROOT=m.w.p.ROOT=m.w.r.p.ROOT=m.w.g.port.p.ROOT=Path(sys.argv[1])
torch.set_num_threads(2)
m.run(*map(Path,sys.argv[2:6]),int(sys.argv[6]))
"""
for j in range(3):
    scratch=root/f"scratch-{j}"
    scratch.mkdir(mode=0o700)
    subprocess.run([sys.executable,"-c",code,root,root/"pivot-418",packed,source,scratch,str(j)],check=True)
for name in ("ribbon","iris","beacon"):
    r=import_module("experiments.cale.pivot_"+name+"_report").main(root)
    out=root/f"pivot-{name}.json"
    with out.open("x") as h:
        print(json.dumps(r,indent=2,allow_nan=False),file=h)
    if out.read_bytes()!=(Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name+" changed")
    print(name,"published match")
PY
```

Use the tokenizer from the same GPU environment to check the disjoint input sets and archived worker digests.

```sh
python - "$PACKED" <<'PY'
from pathlib import Path
from experiments.cale import lab_plan, pivot_strand, pivot_filament, pivot_ribbon, pivot_ruler_gpu as g, preflight
import json,sys
tok=preflight.check_tokenizer(Path(sys.argv[1]))
hashes={}
seen=set()
for name,plan in (("414",pivot_strand),("415",pivot_filament),("418",pivot_ribbon)):
    stems,full=set(),set()
    for a,b in plan.pairs():
        stems.add(frozenset(a[:-1]))
        full.update(map(frozenset,(a,b)))
    assert (len(stems),len(full))==(288,576) and seen.isdisjoint(stems|full)
    seen.update(stems|full)
    if name!="418": continue
    for j in range(3):
        seq=g.encode(tok,j,plan.pairs())
        hashes[name+"-"+str(j)]=lab_plan.digest(seq)
        for group,(words,frame) in zip(seq,g.p.layout(plan.pairs(),j),strict=True):
            for v,word in zip(group,words,strict=True):
                assert len(v)==64 and v[55]==ord(word[-1])-33 and all(tok.encode(c,add_special_tokens=False)==[ord(c)-33] for c in word) and v[58]==v[61]==198
for n,name in [(418,"ribbon"),(419,"iris"),(420,"beacon")]:
    for j in range(3):
        worker=pivot_ribbon.ROOT/f"pivot-{n}/{name}-{j}.json"
        assert json.loads(worker.read_text())["tokens"]==hashes[f"418-{j}"]
print("9 batch digests matched")
PY
```

## Residual streams and downstream clamps

[Studies 414–417](experiments/cale/PIVOT_STRAND.md) examine pairs of synthetic six-letter lists. Study 414 uses its own inputs. Studies 415–417 share a second independent sample. The joint pair hypothesis in 417 was selected after 414, before running the second sample. All counts refer to the first predicted token across the full vocabulary.

### CPU replay from archived predictions

From `labs/circuit_library` in the CPU environment with Node.js installed, run the following commands. The standalone audit reconstructs strict outcomes from the top two scores, verifies all paired sign tails and independently computes the discrete bootstrap using integer polynomials.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_filament_fit > "$OUT/calibration.json"
cmp "$OUT/calibration.json" experiments/cale/pivot-filament-calibration.json
for name in strand filament spine tandem; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
python -m experiments.cale.pivot_strand_overlap > "$OUT/pivot-strand-overlap.json"
cmp "$OUT/pivot-strand-overlap.json" experiments/cale/pivot-strand-overlap.json
python -m experiments.cale.pivot_strand_view > "$OUT/pivot-strand.html"
cmp "$OUT/pivot-strand.html" experiments/cale/pivot-strand.html
node tests/test_cale_pivot_strand_view.cjs
python -m pytest -q tests/test_cale_pivot_strand*.py tests/test_cale_pivot_filament*.py tests/test_cale_pivot_spine*.py tests/test_cale_pivot_tandem*.py
```

### Recompute from the checkpoint

Use the [checkpoint and packed trunk](#head-selection-and-fresh-six-item-lists) with absolute paths `SOURCE` and `PACKED`, a single visible GPU per worker, and the tokenizer, precision and PyTorch kernels used in 410–413. Run the tests above in the GPU environment to include tensor checks. The code below uses one GPU serially. The first three workers generate 414, including the three sets of calibration sums. The next three produce all of 415–417 using the resulting vectors. The public data contains synthetic predictions, diagnostics and aggregate activation contrasts. Weights are required to repeat the interventions.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
OUT=$(mktemp -d)
cp -R experiments/cale/pivot-406 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-lattice.json "$OUT/"
for name in strand filament spine tandem; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
from pathlib import Path
import json, subprocess, sys
from importlib import import_module
from experiments.cale import pivot_filament_fit
root,packed,source=map(Path,sys.argv[1:])
for n in range(414,418):
    (root/f"pivot-{n}").mkdir()
code="""
from pathlib import Path
import sys,torch
from importlib import import_module
m=import_module("experiments.cale.pivot_"+sys.argv[1]+"_gpu")
base=m if sys.argv[1]=="strand" else m.s
base.g.port.p.ROOT=Path(sys.argv[2])
m.p.ROOT=base.p.ROOT=Path(sys.argv[2])
if sys.argv[1]=="tandem":
    m.w.p.ROOT=m.w.f.p.ROOT=m.p.ROOT
torch.set_num_threads(2)
m.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
for n,worker in [(414,"strand"),(415,"tandem")]:
    for j in range(3):
        scratch=root/f"scratch-{n}-{j}"
        scratch.mkdir()
        subprocess.run([sys.executable,"-c",code,worker,root,root/f"pivot-{n}",packed,source,scratch,str(j)],check=True)
    if n==414:
        result=pivot_filament_fit.fit(root)
        with (root/"pivot-filament-calibration.json").open("x") as h:
            print(json.dumps(result,separators=(",",":"),allow_nan=False),file=h)
for name in ("strand","filament","spine","tandem"):
    r=import_module("experiments.cale.pivot_"+name+"_report").main(root)
    out=root/f"pivot-{name}.json"
    with out.open("x") as h:
        print(json.dumps(r,indent=2,allow_nan=False),file=h)
    if out.read_bytes()!=(Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name+" changed")
    print(name,"published match")
PY
```

The GPU program rejects inconsistent native runs, changed prefixes outside the prefix intervention, mismatched treatment arms and failed restorations. A changed numerical environment may require an independent comparison of scores and verdicts.

The following optional tokenizer audit in the GPU environment reconstructs both samples. The three 415 digests also apply to 416 and 417.

```sh
python - "$PACKED" <<'PY'
from pathlib import Path
from experiments.cale import lab_plan, pivot_strand, pivot_filament, pivot_ruler_gpu as g, preflight
import json,sys
tok=preflight.check_tokenizer(Path(sys.argv[1]))
hashes={}
seen=set()
for name,plan in (("414",pivot_strand),("415",pivot_filament)):
    stems,full=set(),set()
    for a,b in plan.pairs():
        stems.add(frozenset(a[:-1]))
        full.update(map(frozenset,(a,b)))
    assert (len(stems),len(full))==(288,576) and seen.isdisjoint(stems|full)
    seen.update(stems|full)
    for j in range(3):
        seq=g.encode(tok,j,plan.pairs())
        hashes[name+"-"+str(j)]=lab_plan.digest(seq)
        for group,(words,frame) in zip(seq,g.p.layout(plan.pairs(),j),strict=True):
            for v,word in zip(group,words,strict=True):
                assert len(v)==64 and v[55]==ord(word[-1])-33 and v[58]==v[61]==198
for n,name in [(414,"strand"),(415,"filament"),(416,"spine"),(417,"tandem")]:
    for j in range(3):
        worker=pivot_strand.ROOT/f"pivot-{n}/{name}-{j}.json"
        assert json.loads(worker.read_text())["tokens"]==hashes[f"{min(n,415)}-{j}"]
print("12 batch digests matched")
PY
```

## Convolution edges and recipient backgrounds

[Studies 410–413](experiments/cale/PIVOT_STENCIL.md) use three disjoint samples. The context and joint transfer analyses (412–413) share their sample and unmodified computation through layer 37. Their native, peer, gate-only and core-only interventions have to match for every score. The 413 hypothesis follows the 410 observation. Its comparison is independent of 410 and shares inputs with 412.

### Replay the raw scores on CPU

From `labs/circuit_library` with the CPU environment and Node.js, run the following. Each report recomputes the paired statistics, including both stratified bootstrap runs. The independent audit reconstructs ordered letter contrasts and exact sign tails from raw rows. The 412 projections at higher precision are recorded by the GPU run. Their raw vectors and weights are absent from this archive.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in stencil kernel weave parcel; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
python -m experiments.cale.pivot_weave_choices > "$OUT/pivot-weave-choices.json"
cmp "$OUT/pivot-weave-choices.json" experiments/cale/pivot-weave-choices.json
python -m experiments.cale.pivot_stencil_view > "$OUT/pivot-stencil.html"
cmp "$OUT/pivot-stencil.html" experiments/cale/pivot-stencil.html
node tests/test_cale_pivot_stencil_view.cjs
python -m pytest -q tests/test_cale_pivot_inlet_audit.py tests/test_cale_pivot_stencil*.py tests/test_cale_pivot_kernel*.py tests/test_cale_pivot_weave*.py tests/test_cale_pivot_parcel*.py
```

### Rerun all interventions

Use the [original checkpoint and packed trunk](#head-selection-and-fresh-six-item-lists) with absolute paths `PACKED` and `SOURCE`. The GPU environment needs one visible CUDA device per process, the Qwen4 PyTorch reference convolution and gated delta kernels, and the tokenizer used for 409. Changes in the kernels, tokenizer or precision can change exact results. Run the tensor tests above in this environment to include PyTorch-specific checks. The following serial version shares a GPU across successive processes. The final worker module emits both 412 and 413 from the same batches. Expect an error if their controls differ.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
umask 077
OUT=$(mktemp -d)
cp -R experiments/cale/pivot-406 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-lattice.json experiments/cale/pivot-ruler.json "$OUT/"
for name in stencil kernel weave parcel; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
names = ("stencil","kernel","weave","parcel")
for i in range(410,414):
    (root / f"pivot-{i}").mkdir()
code = """
from pathlib import Path
import importlib, sys, torch
m = importlib.import_module("experiments.cale.pivot_"+sys.argv[1]+"_gpu")
m.p.ROOT = m.g.port.p.ROOT = Path(sys.argv[2])
if sys.argv[1] == "parcel":
    m.p.shared.ROOT = m.p.ROOT
torch.set_num_threads(2)
m.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
for i,name in ((410,"stencil"),(411,"kernel"),(412,"parcel")):
    for j in range(3):
        private = root / f"scratch-{i}-{j}"
        private.mkdir(mode=0o700)
        subprocess.run([sys.executable,"-c",code,name,root,root/f"pivot-{i}",packed,source,private,str(j)],check=True)
for name in names:
    result = import_module("experiments.cale.pivot_"+name+"_report").main(root)
    out = root / f"pivot-{name}.json"
    with out.open("x") as handle:
        print(json.dumps(result,indent=2,allow_nan=False),file=handle)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name+" report changed")
    print(name,"published match")
PY
```

To verify token positions independently, adapt the [409 tokenizer check](#scalar-interchange-and-recipient-context) to `pivot_stencil`, `pivot_kernel` and `pivot_weave` with the corresponding raw files. The 413 token digests must equal those for 412.

## Scalar interchange and recipient context

[Studies 407–409](experiments/cale/PIVOT_ARROW.md) use 288 new stem pairs per study. Study 407 interchanges a scalar before the projection and tests fixed doses. Study 408 replicates it and separates the two inputs to the gated norm. Study 409 uses the original scan, selecting the edge to the final token in head 5. The supplementary contrast on recipient context uses 408 for discovery and 409 for confirmation. Its family is separate from the three original protocols.

Run in `labs/circuit_library` with the CPU environment and Node.js. The per-study report tests rerun the bootstrap. The additional audit reconstructs both ordered margins and exact tails from the raw letter scores. Tensor unit tests require PyTorch and can run in the GPU environment.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in arrow inlet deposit context_gap; do
  stem=$(printf '%s' "$name" | tr '_' '-')
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$stem-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$stem.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$stem$suffix" "experiments/cale/pivot-$stem$suffix"
  done
done
python -m experiments.cale.pivot_arrow_view > "$OUT/pivot-arrow.html"
cmp "$OUT/pivot-arrow.html" experiments/cale/pivot-arrow.html
node tests/test_cale_pivot_arrow_view.cjs
python -m pytest -q tests/test_cale_pivot_arrow*.py tests/test_cale_pivot_inlet*.py tests/test_cale_pivot_deposit*.py tests/test_cale_pivot_context_gap*.py
```

For a fresh GPU replay use the [same packed trunk and original checkpoint](#head-selection-and-fresh-six-item-lists), with absolute paths for `PACKED` and `SOURCE`. Use the same PyTorch reference implementations of the gated delta rule and causal convolution. Each worker requires one visible CUDA device. A different native kernel or model revision can change the exact scores. The original parameter files stay unchanged.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
umask 077
OUT=$(mktemp -d)
cp -R experiments/cale/pivot-406 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-lattice.json experiments/cale/pivot-ruler.json "$OUT/"
for name in arrow inlet deposit context-gap; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("arrow","inlet","deposit"),407):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    folder = root / f'private-{i}'
    folder.mkdir(mode=0o700)
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,folder,str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
extra = import_module("experiments.cale.pivot_context_gap_report").main(root)
expected = Path("experiments/cale/pivot-context-gap.json").read_bytes()
if (json.dumps(extra, indent=2, allow_nan=False)+"\n").encode() != expected:
    raise RuntimeError("paired test changed")
PY
```

To verify the token roles using the packed tokenizer, run this from the same directory. The three batch digests must match the saved study before decoding. Positions 58 and 61 should both have ID 198.

```sh
python - "$PACKED" <<'PY'
from pathlib import Path
from experiments.cale import lab_plan, pivot_deposit as p, pivot_ruler_gpu as g, preflight
import json, sys
tok=preflight.check_tokenizer(Path(sys.argv[1]))
seqs=[]
for j in range(3):
    seq=g.encode(tok,j,p.pairs())
    assert lab_plan.digest(seq)==json.loads((p.ROOT/f'pivot-409/deposit-{j}.json').read_text())["tokens"]
    seqs.extend(x for batch in seq for x in batch)
assert len(seqs)==4608
print(len(seqs), 'verified input hashes')
for i in range(55,64):
    ids=sorted(set(x[i] for x in seqs))
    print(i,ids,[tok.decode([t]) for t in ids])
PY
```

## Graded lengths and learned weights

[Studies 403–406](experiments/cale/PIVOT_HINGE.md) use separate new sets of prompts. The first tests half-difference magnitudes and matched rotations. The second edits the learned readout using the two frozen axes in the first report. Study 405 predicts B versus D by subtracting those unit axes. Study 406 compares three realized controls after rounding, using the same parameter ablation with output-matched rotations. No stems are reused. Use the CPU environment and Node.js in `labs/circuit_library`. All four CPU replays include the bootstrap. The complete 403 report must match before advancing to 404.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in ruler hinge chord lattice; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
python -m experiments.cale.pivot_hinge_view > "$OUT/pivot-hinge.html"
cmp "$OUT/pivot-hinge.html" experiments/cale/pivot-hinge.html
node tests/test_cale_pivot_hinge_view.cjs
python -m pytest -q tests/test_cale_pivot_ruler*.py tests/test_cale_pivot_hinge*.py tests/test_cale_pivot_chord*.py tests/test_cale_pivot_lattice*.py
```

The independent test in `tests/test_cale_pivot_lattice_audit.py` reads individual letter scores and top-two tokens directly. It checks the orientation of both endpoints, first versus last, the two intervention scopes and the exact sign tails at 0.025/8192. A CPU installation without PyTorch skips the tensor unit tests. Run these in the matching GPU environment.

For a fresh GPU run use the [same packed trunk and original checkpoint](#head-selection-and-fresh-six-item-lists) with absolute paths for `PACKED` and `SOURCE` and one visible CUDA device. Each worker evaluates twenty-four batches per experiment. The 402 score files and report are pinned. The original projection file is never modified. The prefix optimization on layers 0–37 requires exact equality of inputs, expert indices and weights with audited outputs. Any ineligible call falls back to the original batch. Each of studies 404–406 writes a private 2048 × 128 parameter block per worker into the temporary directory for exact restoration. Keep these files local. No checkpoint or block is included here.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
umask 077
OUT=$(mktemp -d)
cp -R experiments/cale/pivot-402 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-twin.json "$OUT/"
for name in ruler hinge chord lattice; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("ruler","hinge","chord","lattice"),403):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    folder = root / f'private-{i}'
    folder.mkdir(mode=0o700)
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,folder,str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
PY
```

## Six wording paths and independent pairs

[Studies 401–402](experiments/cale/PIVOT_TWIN.md) use separate new sets of prompts. The first crosses six inputs. The second repeats the full cube on fresh lists and splits the selected head into paired components. Use the CPU environment and Node.js in `labs/circuit_library`. Both CPU replays include the bootstrap. The complete 401 report must match before advancing to 402.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in cube twin; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in twin; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_cube*.py tests/test_cale_pivot_twin*.py
```

For a fresh GPU run use the [same packed trunk and original checkpoint](#head-selection-and-fresh-six-item-lists) with absolute paths for `PACKED` and `SOURCE` and one visible CUDA device. Each worker evaluates sixteen batches per experiment. The 400 score files and report are pinned. All interventions are in memory. The prefix optimization on layers 0–37 requires exact equality of inputs, expert indices and weights with audited outputs. Any ineligible call falls back to the original batch. No weight file is written.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
cp -R experiments/cale/pivot-400 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-lexeme.json "$OUT/"
for name in cube twin; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("cube","twin"),401):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
PY
```

## Two instruction tokens and a live rerun

[Studies 399–400](experiments/cale/PIVOT_LEXEME.md) use separate new sets of prompts. The first crosses the instruction tokens and measures matched gain changes. The second transplants normalized input components into two projection rows only, rerunning all later computations at the final token. Use the CPU environment and Node.js in `labs/circuit_library`. Both CPU replays include the bootstrap. The complete 399 report must match before advancing to 400. The 496 secondary contrasts were specified during 400, before layer 38 and before any answer outputs. They reuse the same 192 pairs. The live projection and the diagnostic with reduced-precision BF16 reduction disabled are both recorded. The latter never enters the model.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in phrase lexeme; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
python -m experiments.cale.pivot_lexeme_scope_report > "$OUT/pivot-lexeme-scope.json"
cmp "$OUT/pivot-lexeme-scope.json" experiments/cale/pivot-lexeme-scope.json
for name in lexeme; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_phrase*.py tests/test_cale_pivot_lexeme*.py
```

For a fresh GPU run use the [same packed trunk and original checkpoint](#head-selection-and-fresh-six-item-lists) with absolute paths for `PACKED` and `SOURCE` and one visible CUDA device. Each worker evaluates sixteen batches per experiment. The 398 score files and report are pinned. The injection variants are computed in memory. No weight file is written.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
cp -R experiments/cale/pivot-398 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-valve.json "$OUT/"
for name in phrase lexeme; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("phrase","lexeme"),399):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
scope = import_module("experiments.cale.pivot_lexeme_scope_report").main(root)
if json.dumps(scope, indent=2, allow_nan=False) + "\n" != Path("experiments/cale/pivot-lexeme-scope.json").read_text():
    raise RuntimeError("secondary contrasts changed")
PY
```

## Signal direction and learned injection

[Studies 397–398](experiments/cale/PIVOT_VALVE.md) use separate new sets of prompts. The first crosses lengths, directions and three readout factors. The second exchanges two rows of the layer 38 injection matrix, with matched weight-space controls. Use the CPU environment and Node.js in `labs/circuit_library`. Both CPU replays include the bootstrap. The complete 397 report must match before advancing to 398.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in polar valve; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in valve; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_polar*.py tests/test_cale_pivot_valve*.py
```

For a fresh GPU run use the [same packed trunk and original checkpoint](#head-selection-and-fresh-six-item-lists) with absolute paths for `PACKED` and `SOURCE` and one visible CUDA device. Each worker evaluates eight batches per experiment. The 396 score files and report are pinned. The injection variants are computed in memory. No weight file is written.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
cp -R experiments/cale/pivot-396 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-crossbar.json "$OUT/"
for name in polar valve; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("polar","valve"),397):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
PY
```

## Direct residual and final mixer

[Study 395](experiments/cale/PIVOT_MIXER.md) checks the eight direct readout endpoints in each 394 batch, then applies the same frozen interventions to disjoint prompts. These sets have separate decisions. Study 396 then freezes stream four and crosses all four displacements with all four readers on a third set of 192 pairs. All eight three-factor subsets, individual streams, controls and alternative matrices contribute to the CPU replay below. Use the CPU environment and Node.js in `labs/circuit_library`.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in mixer crossbar; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in mixer crossbar; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_mixer*.py tests/test_cale_pivot_crossbar*.py
```

For a fresh GPU run use the [same packed trunk and original checkpoint](#head-selection-and-fresh-six-item-lists) with absolute paths for `PACKED` and `SOURCE` and one visible CUDA device. Each worker evaluates sixteen batches for 395 and eight for 396. The 394 score files and the 394 report are pinned inputs. The up-projection variants are computed in memory. No weight file is written.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
cp -R experiments/cale/pivot-394 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-detour.json "$OUT/"
for name in mixer crossbar; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("mixer","crossbar"),395):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
PY
```

## Attention write and two product clamps

[Studies 393–394](experiments/cale/PIVOT_BYPASS.md) first replay all four terminal writes on the 391 prompts and then test the fixed winner on disjoint stems. The discovery script checks four endpoints against the frozen 391 scores. The test script recomputes discovery before using the fixed site. Work in `labs/circuit_library` with the CPU setup and Node.js. The bootstrap uses two seeds and 1.2 million draws per seed.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in bypass detour; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in bypass; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_bypass*.py tests/test_cale_pivot_detour*.py
```

For a full rerun use the [same model and environment](#head-selection-and-fresh-six-item-lists) with absolute paths for `PACKED` and `SOURCE` and one visible CUDA device. Keep the 391 files intact. Run the three jobs of each study before advancing. Stop if a hash, an original prediction, the winner or a replay check changes. This rerun does not select a new site.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
cp -R experiments/cale/pivot-391 "$OUT/"
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-bilinear.json "$OUT/"
for name in bypass detour; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("bypass","detour"),393):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    if out.read_bytes() != (Path("experiments/cale")/out.name).read_bytes():
        raise RuntimeError(name + " report changed")
    print(name, "published match")
PY
```

## Product arithmetic and independent prompts

[Studies 390–392](experiments/cale/PIVOT_BILINEAR.md) decompose the product at 241 and track the signed changes after the output projection. Study 392 reruns 391 on the same items with alternate controls. Preserve the original 391 verdict. Its published report digest is pinned in the sensitivity script. The CPU replay uses the score files and scalar diagnostics, including all pilot rows. The GPU rerun additionally tests whether the original hidden states, expert packing and 389 scores still agree. Work from `labs/circuit_library` with the CPU setup and Node.js.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in corners bilinear perp; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in bilinear; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_corners*.py tests/test_cale_pivot_bilinear*.py tests/test_cale_pivot_perp*.py
```

For the GPU rerun use the [same packed model and source checkpoint](#head-selection-and-fresh-six-item-lists) with one visible CUDA device. Paths for `PACKED` and `SOURCE` must be absolute. The 390 program requires exact agreement with every original 389 intervention. If the pilot misses its fixed criterion, stop before 391. Never pool pilot and confirmatory subjects. The new scalar trace is calculated in FP64. Its output displacement can differ slightly from the earlier FP32 subtraction. The audit bounds this discrepancy by twice FP32 machine epsilon, with no absolute tolerance. The recorded 389 data still need to replay exactly.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
for n in 384 385 386 388 389; do
  cp -R "experiments/cale/pivot-$n" "$OUT/"
done
cp experiments/cale/pivot-ledger.json experiments/cale/pivot-prism.json "$OUT/"
for name in ferry ledger port prism splithead corners bilinear perp; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("corners","bilinear","perp"),390):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.g.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    print(name, "published match", out.read_bytes()==(Path("experiments/cale")/out.name).read_bytes())
PY
```

## Head selection and fresh six-item lists

[Studies 388 and 389](experiments/cale/PIVOT_PRISM.md) separate a single layer 38 head, the complementary 31 heads, a full value exchange and a full attention write. Study 388 reuses the five-item lists from 386. Both rankings independently chose head 5. Study 389 uses two new sets of 96 pairs. From `labs/circuit_library`, use the CPU environment and Node.js described below. The report checks the original scores and regenerates both bootstrap tails. Use one BLAS thread.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in prism splithead; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in prism; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_prism*.py tests/test_cale_pivot_splithead*.py
```

For a GPU rerun follow the model setup for [384–387](#from-attention-to-the-final-gate) and set `PACKED` and `SOURCE` to absolute paths. The script uses one visible CUDA device and copies the frozen reference scores into a new directory. The gate moments must agree exactly with the 386 FP32 calculation. Rerunning the model is required to test non-final expert reuse, permutation and state restoration. The full 32-head exchange must reproduce the 386 value-only scores. Stop if the head selection changes.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
for n in 384 385 386; do
  cp -R "experiments/cale/pivot-$n" "$OUT/"
done
cp experiments/cale/pivot-ledger.json "$OUT/"
for name in ferry ledger port prism splithead; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("prism","splithead"),388):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
module.port.p.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    print(name, "published match", out.read_bytes()==(Path("experiments/cale")/out.name).read_bytes())
PY
```

## From attention to the final gate

[Studies 384–387](experiments/cale/PIVOT_FERRY.md) follow the activated gate at input 241 of the last shared expert. Study 384 tests a specific head pair. The survey in 385 uses the same prompts. Study 386 tests the selected site on new stems. Its source control misses the angle criterion. Study 387 tests alternative controls on exactly the same items. Start in `labs/circuit_library` with the [CPU requirements](README.md) and Node.js. The first block reconstructs the results from the scores and scalar summaries. It does not check the hidden-state equalities that require the model.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for name in ferry ledger port turn; do
  python -m "experiments.cale.pivot_${name}" > "$OUT/pivot-$name-inputs.json"
  python -m "experiments.cale.pivot_${name}_report" > "$OUT/pivot-$name.json"
  for suffix in -inputs.json .json; do
    cmp "$OUT/pivot-$name$suffix" "experiments/cale/pivot-$name$suffix"
  done
done
for name in ferry port; do
  python -m "experiments.cale.pivot_${name}_view" > "$OUT/pivot-$name.html"
  cmp "$OUT/pivot-$name.html" "experiments/cale/pivot-$name.html"
  node "tests/test_cale_pivot_${name}_view.cjs"
done
python -m pytest -q tests/test_cale_pivot_ferry*.py tests/test_cale_pivot_ledger*.py tests/test_cale_pivot_port*.py tests/test_cale_pivot_turn*.py tests/test_cale_trio.py
```

For a new GPU run use a separate clean checkout with the same packed model, original source checkpoint and one visible CUDA device as in 383. The following procedure isolates all generated scores in a new directory. Use the complete checkpoint for the routed experts. The PLE write at zero-based layer 1 must be included. The 386 code checks that the prespecified rule still selects layer 38 attention. Stop and investigate any change in that selection.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
for name in ferry ledger port turn; do
  cp "experiments/cale/pivot-$name-inputs.json" "$OUT/"
done
python - "$OUT" "$PACKED" "$SOURCE" <<'PY'
import json, subprocess, sys
from pathlib import Path
from importlib import import_module
root, packed, source = map(Path, sys.argv[1:])
for i, name in enumerate(("ferry","ledger","port","turn"),384):
    ident = "experiments.cale.pivot_" + name
    dest = root / f"pivot-{i}"
    dest.mkdir()
    for j in range(3):
        code = """
import importlib, sys, torch
from pathlib import Path
module = importlib.import_module(sys.argv[1])
module.p.ROOT = Path(sys.argv[2])
if sys.argv[1].endswith('turn_gpu'):
    module.p.port.ROOT = module.p.ROOT
torch.set_num_threads(2)
module.run(*map(Path,sys.argv[3:7]),int(sys.argv[7]))
"""
        subprocess.run([sys.executable,"-c",code,ident+"_gpu",root,dest,packed,source,root/"unused",str(j)],check=True)
    out = root / f"pivot-{name}.json"
    report = import_module(ident+"_report").main(root)
    with out.open("x") as fp:
        print(json.dumps(report, indent=2, allow_nan=False), file=fp)
    print(name, "published match", out.read_bytes()==(Path("experiments/cale")/out.name).read_bytes())
PY
```

## A prospective test of channel 241

[Study 383](experiments/cale/PIVOT_QUILL.md) follows up the concentration of errors on J in study 381. Use the independent J/K sets only. Keep all losses, ties and gains separate. The sign comparisons test transitions. The margin tests evaluate score differences.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_duet > "$OUT/pivot-duet-inputs.json"
python -m experiments.cale.pivot_duet_report > "$OUT/pivot-duet.json"
cmp "$OUT/pivot-duet-inputs.json" experiments/cale/pivot-duet-inputs.json
cmp "$OUT/pivot-duet.json" experiments/cale/pivot-duet.json
python -m experiments.cale.pivot_duet_view > "$OUT/pivot-duet.html"
cmp "$OUT/pivot-duet.html" experiments/cale/pivot-duet.html
node tests/test_cale_pivot_duet_view.cjs
python -m pytest -q tests/test_cale_pivot_duet*.py
```

With the same model and one visible CUDA device, use the following commands for an independent rerun. This recomputes all 40 layers without the earlier private caches. Use the published selection and matrix norms from 381.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused" "$OUT/pivot-383"
for f in pivot-duet-inputs.json pivot-quill.json; do
  ln -s "$PWD/experiments/cale/$f" "$OUT/$f"
done
for j in 0 1 2; do
  python -m experiments.cale.pivot_duet_gpu "$OUT/pivot-383" "$PACKED" "$SOURCE" "$OUT/unused" "$j"
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_duet_report as duet
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
out = root / "pivot-duet.json"
with out.open("x") as f:
    print(json.dumps(duet.main(root), indent=2, allow_nan=False), file=f)
print("published match", out.read_bytes() == Path("experiments/cale/pivot-duet.json").read_bytes())
PY
```

## Layer 39 columns and restored coordinates

[Studies 380–382](experiments/cale/PIVOT_QUILL.md) compare original and rewritten last-item requests against first-item controls on the same 384 newly reserved stems. [Explore the columns](experiments/cale/pivot-quill.html) offline. The CPU replay requires Python 3.12, the CPU test dependencies and Node.js. It verifies the audit tables and reconstructs the contrasts from stored scores. Exact replay of hidden states requires the GPU step.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_quill > "$OUT/pivot-quill-inputs.json"
python -m experiments.cale.pivot_quill_report > "$OUT/pivot-quill.json"
python -m experiments.cale.pivot_quill_path_report > "$OUT/pivot-quill-path.json"
python -m experiments.cale.pivot_quill_view > "$OUT/pivot-quill.html"
for f in "$OUT"/*; do cmp "$f" "experiments/cale/$(basename "$f")"; done
node tests/test_cale_pivot_quill_view.cjs
python -m pytest -q tests/test_cale_pivot_quill*.py
```

For new measurements make one CUDA device visible. Use the same `PACKED` scaffold, full `SOURCE` checkpoint and GPU environment as study 378. Use the published 378 scores for calibration checks. The host needs space for private last-token caches and for the paired 64-row activations in RAM. Use a new, private directory. Keep the three cache files on the inference host. They allow the second and third stages to avoid another full forward pass.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/private" "$OUT/pivot-380" "$OUT/pivot-381" "$OUT/pivot-382"
for f in pivot-378 pivot-quill-inputs.json; do
  ln -s "$PWD/experiments/cale/$f" "$OUT/$f"
done
for n in 380 381 382; do
  case "$n" in
    380) key=quill ;;
    381) key=quill_edit ;;
    382) key=quill_path ;;
  esac
  for j in 0 1 2; do
    python -m "experiments.cale.pivot_${key}_gpu" "$OUT/pivot-$n" "$PACKED" "$SOURCE" "$OUT/private" "$j"
  done
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_quill_report as main, pivot_quill_path_report as path
root = Path(sys.argv[1])
for key, module in [("quill", main), ("quill-path", path)]:
    out = root / ("pivot-"+key+".json")
    with out.open("x") as f:
        print(json.dumps(module.main(root), indent=2, allow_nan=False), file=f)
    print(key, "published match", out.read_bytes() == (Path("experiments/cale") / out.name).read_bytes())
PY
```

Preserve 64 tokens, rotation by 17 rows, the checkpoint tensor check and exact baseline replay. The raw scores cover the first answer token, including the vocabulary top two and 26 uppercase letters. No generated continuation is graded. Keep all ties and native failures. Do not count the paired instructions as additional independent stems. Individual column tests, exchange and selective restoration were specified during the native forward pass before inspecting the outputs. They reuse the main items. Keep all 512 comparisons, including failed gates. The selection metadata and actual displacements are sufficient for the CPU consistency checks. Reconstructing the vectors, QR basis and matrix copies requires the source checkpoint and private replay.

## Expert counts and transfer to new prompts

[Studies 374–377](experiments/cale/PIVOT_ATLAS.md) separate changes caused by grouped arithmetic from signals in shared expert 39. The [offline comparison](experiments/cale/pivot-atlas.html) includes all 62 previous errors and all 1,536 new test lists, including ties and errors. Each test stem is the unit of analysis. Keep the original 32 calibration stems out of testing. The same calibration is repeated on each worker as a check.

Recompute the two reports from the stored summaries of activations and recorded vocabulary scores. With the CPU dependencies and Node.js, run from this directory.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_atlas > "$OUT/pivot-atlas-inputs.json"
python -m experiments.cale.pivot_tally_report > "$OUT/pivot-tally.json"
python -m experiments.cale.pivot_atlas_report > "$OUT/pivot-atlas.json"
python -m experiments.cale.pivot_atlas_specificity > "$OUT/pivot-atlas-specificity.json"
python -m experiments.cale.pivot_atlas_view > "$OUT/pivot-atlas.html"
for f in "$OUT"/*; do cmp "$f" "experiments/cale/$(basename "$f")"; done
node tests/test_cale_pivot_atlas_view.cjs
python -m pytest -q tests/test_cale_pivot_tally*.py tests/test_cale_pivot_atlas*.py
```

For independent GPU measurements use the same local `PACKED` scaffold and full `SOURCE` weights as the preceding study. One CUDA device must be visible to each worker. Keep 64 prompts of 64 tokens, BF16, all 256 experts and top-eight routing. The first run passes only the other prompts’ assignment counts to the replacement. The second uses constant-size batched matrix multiplication and discards unselected positions. It also verifies the hidden states under a 17-row rotation. Read the original screen and previous strict-error comparison from the published tree.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
for f in pivot-screen.json pivot-366 pivot-372 pivot-atlas-inputs.json; do
  ln -s "$PWD/experiments/cale/$f" "$OUT/$f"
done
for n in 374 376; do
  case "$n" in
    374) key=tally ;;
    376) key=atlas ;;
  esac
  mkdir "$OUT/pivot-$n"
  for j in 0 1 2; do
    python -m "experiments.cale.pivot_${key}_gpu" "$OUT/pivot-$n" "$PACKED" "$SOURCE" "$OUT/unused" "$j"
  done
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_tally_report as tally, pivot_atlas_report as atlas
from experiments.cale import pivot_atlas_specificity as pairs
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
for key, module in (("tally", tally), ("atlas", atlas), ("atlas-specificity", pairs)):
    report = module.main(root)
    path = root / ("pivot-"+key+".json")
    with path.open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
    print(key, "published match", path.read_bytes() == (Path("experiments/cale") / path.name).read_bytes())
PY
```

For 374 each mask bit indicates a mismatch after that layer. The three masks compare the target to the screen, the changed batch and the opposite side of the same intervention. For 376 the signal is calculated only from the N recipients in calibration. Injection into a different recipient tests transfer. Removing its projected component from the live change tests alignment. A CPU replay checks the stored measurements. Repeating the layer-wise comparisons and reconstructing the directions from activations requires the GPU run.

The secondary letter-by-letter analysis was fixed while the GPU jobs were running, before their layer 39 outcomes were inspected. It compares each ordered pair of letters only when the true choice is one of the other two letters in the quartet. Keep it separate from the primary test on the same prompts.

The first transfer run stopped at the BF16 displacement check for injected directions. A preflight test on the adjusted replay still used the former amplitude. It was corrected to reconstruct all three actual vectors from their recorded scales before launching the next run. That run stopped at a separate displacement check for the local control. No scores were exported by either stopped GPU run. Keep the same 3 percent gate and all original rows. The final implementation measures the original nominal dose, then uses 18 bisections on the same direction and records the closest measured length for both comparisons. It uses no ranking by answer quality. Check the lengths and direction cosines in the recorded data.

## Unedited answers and three coordinates

[Study 378 and its analysis](experiments/cale/PIVOT_ATLAS.md) use 384 additional stems. No test row undergoes a layer 34 head change. Only the original 32 calibration stems are reused to fit four bases. Require the induced template checksums and calibration outputs from the previous study. Run the preceding count and transfer checks as well.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_plane > "$OUT/pivot-plane-inputs.json"
cmp "$OUT/pivot-plane-inputs.json" experiments/cale/pivot-plane-inputs.json
python -m experiments.cale.pivot_plane_report > "$OUT/pivot-plane.json"
cmp "$OUT/pivot-plane.json" experiments/cale/pivot-plane.json
python -m experiments.cale.pivot_plane_view > "$OUT/pivot-plane.html"
cmp "$OUT/pivot-plane.html" experiments/cale/pivot-plane.html
node tests/test_cale_pivot_plane_view.cjs
python -m pytest -q tests/test_cale_pivot_plane*.py
```

For the GPU replay first complete the 376 GPU protocol. Reuse its `OUT` directory including the regenerated `pivot-376` and `pivot-atlas.json`. This uses the same one-device worker contract and requires the original checkpoint for all 40 layers.

```sh
set -eu
test -s "$OUT/pivot-atlas.json"
ln -s "$PWD/experiments/cale/pivot-plane-inputs.json" "$OUT/pivot-plane-inputs.json"
mkdir "$OUT/pivot-378"
for j in 0 1 2; do
  python -m experiments.cale.pivot_plane_gpu "$OUT/pivot-378" "$PACKED" "$SOURCE" "$OUT/unused" "$j"
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_plane_report as plane
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
out = root / "pivot-plane.json"
with out.open("x") as f:
    print(json.dumps(plane.main(root), indent=2, allow_nan=False), file=f)
print("published match", out.read_bytes() == Path("experiments/cale/pivot-plane.json").read_bytes())
PY
```

Rank the clean shared output against four training templates. For the unrelated control the letter rank within ABCD corresponds to the same rank within JKLM and conversely. Decode, remove coordinates and exchange coordinates separately. The second operation never takes a test answer as input. The third knows the paired recipient index. Keep the standard target, control and unchanged full-vector paths separate and retain every dose violation.

## Matched stems and native errors

[Studies 366–372](experiments/cale/PIVOT_RESCUE.md) compare four ending families on identical four-letter stems. The separate error screen selects one order per stem before intervention. The [offline view](experiments/cale/pivot-rescue.html) shows the original baselines, all rotations and the matched controls. The [batch replay](experiments/cale/pivot-company.json) is a follow-up on all 62 strict errors. It does not supply additional independent stems.

Run from this directory with the CPU dependencies and Node.js. These commands recompute the selection, statistics, batch audit and offline view from the recorded data.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_screen_report > "$OUT/pivot-screen.json"
for key in paired challenge; do
  python -m experiments.cale.pivot_rescue_report "$key" > "$OUT/pivot-rescue-$key.json"
done
python -m experiments.cale.pivot_company_report > "$OUT/pivot-company.json"
python -m experiments.cale.pivot_rescue_view > "$OUT/pivot-rescue.html"
for f in "$OUT"/*; do cmp "$f" "experiments/cale/$(basename "$f")"; done
node tests/test_cale_pivot_rescue_view.cjs
python -m pytest -q tests/test_cale_pivot_screen*.py tests/test_cale_pivot_rescue*.py tests/test_cale_pivot_company*.py
```

For a fresh GPU run use the same local `PACKED` scaffold, full `SOURCE` checkpoint and one visible CUDA device per worker as in the previous study. Run on an idle device with enough memory for the layer stream. Keep the original 64-row batches and BF16 arithmetic. Each worker reads the published selection from the package, so first compare the newly measured screen byte for byte. If it differs, retain the discrepancy and stop before running the dependent arms.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
python -m experiments.cale.pivot_screen "$PACKED" > "$OUT/inputs.json"
cmp "$OUT/inputs.json" experiments/cale/pivot-screen-inputs.json
for n in 366 368 370 372; do
  case "$n" in
    366) key=screen ;;
    368|370) key=rescue ;;
    372) key=company ;;
  esac
  mkdir "$OUT/pivot-$n"
  for j in 0 1 2; do
    python -m "experiments.cale.pivot_${key}_gpu" "$OUT/pivot-$n" "$PACKED" "$SOURCE" "$OUT/unused" "$j"
  done
  if test "$n" = 366; then
    python - "$OUT" <<'PY'
from experiments.cale import pivot_screen_report as screen
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
with (root / "pivot-screen.json").open("x") as f:
    print(json.dumps(screen.main(root), indent=2, allow_nan=False), file=f)
PY
    cmp "$OUT/pivot-screen.json" experiments/cale/pivot-screen.json
  fi
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_rescue_report as rescue, pivot_company_report as company
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
for key in ("paired", "challenge", "company"):
    report = company.main(root) if key == "company" else rescue.main(key, root)
    name = "pivot-company.json" if key == "company" else "pivot-rescue-" + key + ".json"
    with (root / name).open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
    print(key, "published match", (root / name).read_bytes() == (Path("experiments/cale") / name).read_bytes())
PY
```

The strict error criterion requires the same unique wrong choice on the initial screen, a separate native call and all three in-batch baselines. Keep ties, changed winners and damage to other recipients visible. In the replay, a target is eligible for replacement only if all its expert inputs, selected indices and routing weights match exactly. The replacement copies one row of the original routed output for that layer. Recorded score equality covers the top two vocabulary entries and all 26 capital letters. A CPU replay checks the stored differences and scores. New activation comparisons require the GPU workers.

## Which part of the expert block

[Studies 354–365](experiments/cale/PIVOT_EXPERTS.md) hold the later attention writes fixed and test five-item lists on the same Qwen4 checkpoint. The [offline comparison](experiments/cale/pivot-experts.html) includes the individual stems, controls, four ending groups and the two cohorts. The first study varies the input to routed experts separately from the indices and their weights. The second uses disjoint lists to separate the shared output, its scalar gate and the four injection gains. A separate prediction compares ending families on the second study. Keep this analysis separate from the primary decisions.

Recalculate the reports from this directory. The Python tests independently recount the 78,336 first-token comparisons including natural, repeated and restoration conditions. The statistical units are the 96 stems per cohort in each study.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_dispatch_gate
for key in dispatch injection injection_boundary; do
  python -m "experiments.cale.pivot_${key}_report" > "$OUT/$key.json"
  name=$(printf '%s' "$key" | tr _ -)
  cmp "$OUT/$key.json" "experiments/cale/pivot-$name.json"
done
python -m experiments.cale.pivot_experts_view > "$OUT/experts.html"
cmp "$OUT/experts.html" experiments/cale/pivot-experts.html
node tests/test_cale_pivot_experts_view.cjs
python -m pytest -q tests/test_cale_pivot_dispatch*.py tests/test_cale_pivot_injection*.py
```

For fresh measurements, use the GPU worker environment and matching checkpoint of 338. Set `PACKED` and `SOURCE` as below, with one visible GPU per worker. Preserve the batch of 64, grouped BF16 operations, tokenization and checkpoint. Keep the published tree for calibration and digest checks. Run from this directory with a fresh output location.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused" "$OUT/pivot-354check"
cp experiments/cale/pivot-tap.json "$OUT/"
for key in dispatch injection; do
  python -m "experiments.cale.pivot_$key" "$PACKED" > "$OUT/in-$key.json"
  cmp "$OUT/in-$key.json" "experiments/cale/pivot-$key-inputs.json"
done
python -m experiments.cale.pivot_dispatch_pilot "$OUT/pivot-354check" "$PACKED" "$SOURCE" "$OUT/unused" 0
python - "$OUT" <<'PY'
from experiments.cale.pivot_dispatch_gate import eligibility
from pathlib import Path
import sys
pilot = eligibility(Path(sys.argv[1]))
print(pilot)
if not pilot["pass"]:
    raise SystemExit("ineligible pilot")
PY
for key in dispatch injection; do
  case "$key" in
    dispatch) runs="354 356 358" ;;
    injection) runs="360 362 364" ;;
  esac
  for n in $runs; do
    mkdir "$OUT/pivot-$n"
    for job in 0 1 2; do
      python -m "experiments.cale.pivot_${key}_gpu" "$OUT/pivot-$n" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
    done
  done
done
python - "$OUT" <<'PY'
from importlib import import_module
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for key in ("dispatch", "injection", "injection_boundary"):
    result = import_module("experiments.cale.pivot_"+key+"_report").main(root)
    path = root / ("pivot-"+key.replace("_","-")+".json")
    with path.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    print(key, result["repeated"])
PY
```

The initial synthetic dispatch test rejected a shape assertion before any intervention jobs ran. The corrected check respects the flattened token dimension. Each rotation includes the same separate natural rows and an in-batch clean row. Keep the recorded differences between clean rows, including runner-up changes. The workers check the original checkpoint columns, actual post-attention residual, shared term and addition at every site. The boundary prediction was fixed after the first study, while the second was running and before its scores were inspected. Its 64 comparisons fit alongside 200 primary comparisons in the same 512-test budget. No prompt from the first study counts as a new item in the second.

## Which rival and which path

[Two-input means](experiments/cale/PIVOT_MIDPOINT.md), [four-way controls](experiments/cale/PIVOT_QUARTET.md) and [clamped downstream writes](experiments/cale/PIVOT_CARRY.md) test the cause of the score transfer observed in 338–343. Use the [prefix explorer](experiments/cale/pivot-rival.html) offline. Each prefix is the statistical unit. Keep the matched cues and head controls paired.

To reproduce the reported statistics from the records, run from this directory.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for task in midpoint quartet carry; do
  python -m "experiments.cale.pivot_${task}_report" > "$OUT/$task.json"
  cmp "$OUT/$task.json" "experiments/cale/pivot-$task.json"
done
python -m experiments.cale.pivot_rival_view > "$OUT/view.html"
cmp "$OUT/view.html" experiments/cale/pivot-rival.html
node tests/test_cale_pivot_rival_view.cjs
python -m pytest -q tests/test_cale_pivot_midpoint*.py tests/test_cale_pivot_quartet*.py tests/test_cale_pivot_carry*.py tests/test_cale_pivot_rival_view.py
```

To repeat the interventions, use the same original checkpoint, packed reader, 64-row batches, token layouts and GPU worker environment as 338. Keep the distributed calibration checks and raw scores in the published tree for comparison. The programs read historical references there even when measuring into a new directory. The baseline calibration pairs are sentinels only. No fitted displacement enters the tested prompt histories. The scripts accept one visible GPU per worker. Run sequentially or distribute the three jobs per folder.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
mkdir "$OUT/unused"
cp experiments/cale/pivot-tap.json "$OUT/"
for task in midpoint quartet carry; do
  python -m "experiments.cale.pivot_$task" "$PACKED" > "$OUT/in-$task.json"
  cmp "$OUT/in-$task.json" "experiments/cale/pivot-$task-inputs.json"
  case "$task" in
    midpoint) runs="344" ;;
    quartet) runs="346 348" ;;
    carry) runs="350 352" ;;
  esac
  for n in $runs; do
    mkdir "$OUT/pivot-$n"
    for job in 0 1 2; do
      python -m "experiments.cale.pivot_${task}_gpu" "$OUT/pivot-$n" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
    done
  done
done
python - "$OUT" <<'PY'
from importlib import import_module
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for task in ("midpoint", "quartet", "carry"):
    result = import_module("experiments.cale.pivot_"+task+"_report").main(root)
    with (root / ("pivot-"+task+".json")).open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print(task, result["repeated"])
PY
```

Compare the token layout and input digests against the manifests, then verify calibration records, score deltas, all unique winners, excluded ties and control checks. The first implementation of the 350 audit failed on layer 35. It checked the MLP result against the residual before intervention. The corrected implementation verifies the exact residual returned by the gate including the attention clamp. No scores from the failed run entered the report. Different hardware or library versions can change low-order bits. Keep any discrepancies and assess them before combining evidence.

## Layer 34 block removal and natural exchange

[Studies 338–343](experiments/cale/PIVOT_SPLIT.md) compare two new cohorts of lists in two layouts. Each layout uses the same 192 test pairs. Interventions use weights read from the original checkpoint and natural activations from the two different prompts. Rebuild the paired interval decisions and [interactive comparison](experiments/cale/pivot-split.html) from the saved per-prompt records.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
python -m experiments.cale.pivot_split_report > "$OUT/pivot-split.json"
cmp "$OUT/pivot-split.json" experiments/cale/pivot-split.json
python -m experiments.cale.pivot_split_view > "$OUT/pivot-split.html"
cmp "$OUT/pivot-split.html" experiments/cale/pivot-split.html
node tests/test_cale_pivot_split_view.cjs
python -m pytest -q tests/test_cale_pivot_split*.py
```

For fresh raw measurements supply the same packed reader and source weights as in the previous study. The first redundant numerical audit failed. The repeat must recover every prior score and norm, then reproduce the matched-shape control lengths exactly. 342–343 are a numerical replay of 340–341 and use the same model inputs. The modules refuse to overwrite their raw files. Keep precision, tokenization, device count per worker and batch shape identical. The tokenizer check and projection matrix digest must match. Verify the head interventions in the GPU environment, where the Torch tests run. Execute one worker at a time on one visible GPU or distribute independent workers across three devices.

```sh
set -e
umask 077
OUT=$(mktemp -d)
python -m experiments.cale.pivot_split "$PACKED" > "$OUT/inputs.json"
cmp "$OUT/inputs.json" experiments/cale/pivot-split-inputs.json
cp experiments/cale/pivot-tap.json experiments/cale/pivot-aligned.json "$OUT/"
mkdir "$OUT/unused" "$OUT/pivot-338" "$OUT/pivot-340" "$OUT/pivot-342"
for study in 338 340; do
  for job in 0 1 2; do
    python -m experiments.cale.pivot_split_gpu "$OUT/pivot-$study" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  done
done
for job in 0 1 2; do
  python -m experiments.cale.pivot_split_replay_gpu "$OUT/pivot-342" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_split_report
out = Path(sys.argv[1])
with (out / "pivot-split.json").open("x") as f:
    print(json.dumps(pivot_split_report.main(out), indent=2, allow_nan=False), file=f)
PY
```

Recheck the projection endpoint and upstream hashes, both complete cohorts and the separate reference batch. Preserve all disagreements, including downstream drift and null or opposite signs. Reproducing the report from recorded scores does not test new hardware or an independent prompt distribution.

## Layer 34 heads and projection columns

[Studies 332–337](experiments/cale/PIVOT_CONDUIT.md) follow a controlled last-letter signal through a recurrent state read, gated value heads and the checkpoint output matrix. Only two evaluation cohorts are independent. The [offline comparison](experiments/cale/pivot-conduit.html) shows all 39,168 repeated decisions, including the original numerical mismatch and the matched-layout repeat.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for key in conduit columns aligned; do
  python -m experiments.cale.pivot_conduit_report "$key" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_conduit_view > "$OUT/pivot-conduit.html"
cmp "$OUT/pivot-conduit.html" experiments/cale/pivot-conduit.html
node tests/test_cale_pivot_conduit_view.cjs
python -m pytest -q tests/test_cale_pivot_conduit.py tests/test_cale_pivot_alignment.py tests/test_cale_pivot_conduit_report.py tests/test_cale_pivot_conduit_view.py
```

To measure new scores, keep all frozen reports in place and supply the packed checkpoint and original source as described below. Each invocation needs a single visible GPU. Keep the checkpoint, tokenizer, batch shape and numerical environment fixed. The second study verifies the original calibration outputs and fitted array hashes. Any differences require separate analysis. The fresh files are written outside the repository.

```sh
set -e
umask 077
OUT=$(mktemp -d)
cp experiments/cale/pivot-tap.json experiments/cale/pivot-reread.json "$OUT/"
mkdir "$OUT/unused" "$OUT/pivot-332" "$OUT/pivot-334" "$OUT/pivot-336"
for job in 0 1 2; do
  python -m experiments.cale.pivot_conduit_gpu "$OUT/pivot-332" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_conduit_gpu "$OUT/pivot-334" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_alignment_gpu "$OUT/pivot-336" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_conduit_report
out = Path(sys.argv[1])
for key in ("conduit","columns","aligned"):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(pivot_conduit_report.main(key,out), indent=2, allow_nan=False), file=f)
PY
```

The first cross-run comparison failed exact equality of layer 34 path statistics in 15/192 pairs. Both runs are preserved. The numerical control restored equality by matching upstream batch composition. Downstream scores still differed. The selected heads carried most of the conditional score effect. The strict winner and joint weight criteria failed and the unmodified task retained perfect accuracy after selected column removal.

## Dose and downstream reads

[Studies 328–331](experiments/cale/PIVOT_STRIDE.md) use independent calibration and four panels with no reused prefix sets. Equal shifts in both directions test whether a change in the baseline margin can account for the asymmetry. A second experiment separates the immediate layer 34 path to the last row from five subsequent reads of the preceding row. The [offline viewer](experiments/cale/pivot-stride.html) covers all 26,112 repeated first-token decisions on 384 test pairs.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for key in stride reread; do
  python -m experiments.cale.pivot_stride_report "$key" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_stride_view > "$OUT/pivot-stride.html"
cmp "$OUT/pivot-stride.html" experiments/cale/pivot-stride.html
node tests/test_cale_pivot_stride_view.cjs
python -m pytest -q tests/test_cale_pivot_stride.py tests/test_cale_pivot_stride_report.py tests/test_cale_pivot_stride_view.py
```

To measure new scores, keep all frozen reports in place and supply the packed checkpoint and original source as described below. Each invocation needs a single visible GPU. Keep the checkpoint, tokenizer, batch shape and numerical environment fixed. The second study verifies the original calibration outputs and fitted array hashes. Any differences require separate analysis. The fresh files are written outside the repository.

```sh
set -e
umask 077
OUT=$(mktemp -d)
cp experiments/cale/pivot-tap.json "$OUT/"
mkdir "$OUT/unused" "$OUT/pivot-328" "$OUT/pivot-330"
for job in 0 1 2; do
  python -m experiments.cale.pivot_stride_gpu "$OUT/pivot-328" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_stride_gpu "$OUT/pivot-330" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_stride_report
out = Path(sys.argv[1])
for key in ("stride","reread"):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(pivot_stride_report.main(key,out), indent=2, allow_nan=False), file=f)
PY
```

Before scoring, two small tensor tests exposed broadcasting errors. The first read-repair job stopped before writing scores because editing one row and repeating the layer failed an exact equality check. The successful repeat exchanged the cut and open inputs for that layer to maintain the batch composition. Both swapped outputs and every untouched row had to match exactly. The original failure's numerical cause is unconfirmed. The combined margin criterion passed only for the immediate layer 34 path. No path passed the joint strict winner criterion. A 1.5× shift was a stress test with substantial first-cue errors.

## Calibrated components and layer 34

[Studies 324–327](experiments/cale/PIVOT_AXIS.md) distinguish a binary readout, changing an answer, and the incremental contribution of one layer. A separate calibration set supplies the direction for each known letter pair and layer. The [offline viewer](experiments/cale/pivot-axis.html) includes all 26,112 first-token decisions on 384 test pairs. Repeated conditions are not independent samples.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=$(mktemp -d)
for key in axis locus; do
  python -m "experiments.cale.pivot_${key}_report" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_axis_view > "$OUT/pivot-axis.html"
cmp "$OUT/pivot-axis.html" experiments/cale/pivot-axis.html
node tests/test_cale_pivot_axis_view.cjs
python -m pytest -q tests/test_cale_pivot_axis.py tests/test_cale_pivot_axis_report.py tests/test_cale_pivot_locus.py tests/test_cale_pivot_locus_report.py tests/test_cale_pivot_axis_view.py
```

To measure new scores, keep all frozen reports in place and supply the packed checkpoint and original source as described below. Each invocation needs a single visible GPU. Keep the checkpoint, tokenizer, batch shape and numerical environment fixed. The second study verifies the original calibration outputs and fitted array hashes. Any differences require separate analysis. The fresh files are written outside the repository.

```sh
set -e
umask 077
OUT=$(mktemp -d)
cp experiments/cale/pivot-tap.json "$OUT/"
mkdir "$OUT/unused" "$OUT/pivot-324" "$OUT/pivot-326"
for job in 0 1 2; do
  python -m experiments.cale.pivot_axis_gpu "$OUT/pivot-324" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_locus_gpu "$OUT/pivot-326" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_axis_report, pivot_locus_report
out = Path(sys.argv[1])
for key, module in (("axis",pivot_axis_report), ("locus",pivot_locus_report)):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(module.main(out), indent=2, allow_nan=False), file=f)
PY
```

The first study retains every control failure. Its original 256-test divisor was strengthened to 512 before outcome scoring after a dummy count found 288 terms. The second study used new prefixes, the same thresholds and a prespecified BF16 matching procedure. The first launch stopped before scoring because a check incorrectly assumed that cumulative changes and undo shared the same incoming state. Each undo is now checked against its own unedited stream and verified through the last layer. All direct and conditional controls then passed the geometry criteria. The T to B transition failed in both new cohorts, despite a positive margin shift. Do not infer general bidirectional transfer or a necessary storage site.

## Order and disjoint letter transfer

[Studies 318–323](experiments/cale/PIVOT_ORDER.md) separate alphabetic order from position, exchange activations between disjoint lists, then move the selected letter while holding the donor cue fixed. The [offline viewer](experiments/cale/pivot-order.html) covers 57,600 first-token records including repeated controls on 960 distinct four-letter sets. From this directory, use the environment below to rebuild the three reports, check every displayed decision and print the post hoc intersection for each pair.

```sh
set -e
OUT=$(mktemp -d)
for key in order foreign permute; do
  python -m "experiments.cale.pivot_${key}_report" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_order_view > "$OUT/pivot-order.html"
cmp "$OUT/pivot-order.html" experiments/cale/pivot-order.html
node tests/test_cale_pivot_order_view.cjs
python -m experiments.cale.pivot_order_joint
python -m pytest -q tests/test_cale_pivot_order.py tests/test_cale_pivot_order_report.py tests/test_cale_pivot_foreign.py tests/test_cale_pivot_foreign_report.py tests/test_cale_pivot_order_view.py tests/test_cale_pivot_permute.py tests/test_cale_pivot_permute_report.py tests/test_cale_pivot_order_joint.py
```

For fresh runs use the same checkpoint and packed layers described below. Each process uses one visible GPU. The filter audit checks all six weight digests against the prior report. No separate calibration files are required.

```sh
set -e
umask 077
OUT=$(mktemp -d)
cp experiments/cale/pivot-tap.json "$OUT/"
mkdir "$OUT/unused" "$OUT/pivot-318" "$OUT/pivot-320" "$OUT/pivot-322"
for job in 0 1 2; do
  python -m experiments.cale.pivot_order_gpu "$OUT/pivot-318" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_foreign_gpu "$OUT/pivot-320" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_permute_gpu "$OUT/pivot-322" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
from pathlib import Path
import json, sys
from experiments.cale import pivot_order_report, pivot_foreign_report, pivot_permute_report
out = Path(sys.argv[1])
for key, module in zip(("order","foreign","permute"),(pivot_order_report,pivot_foreign_report,pivot_permute_report)):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(module.main(out), indent=2, allow_nan=False), file=f)
PY
```

The later studies check the original order and foreign report hashes for the predeclared selection. Keep the committed files in the module directory and write new scores to a fresh directory. Compare original accuracy gates and matched controls before interpreting a new run. Pair intersections are descriptive. The last-letter transfer passed the predeclared tests for both recipient cues. The first-letter transfer did not pass every test. Changing other rows of the batch altered the winner in 28 of 768 repeated comparisons.

## Single temporal edges and propagation

[Studies 312–317](experiments/cale/PIVOT_SPLICE.md) remove and reinstate a single use of a filter coefficient, separate two state updates, then test the same intervention under two other prompt formats. The [offline viewer](experiments/cale/pivot-splice.html) includes all six samples. Python recomputes the scores. Node.js checks the display for both targets of all 73,728 first-token decisions. Run from this directory with the environment below.

```sh
set -e
OUT=$(mktemp -d)
for key in splice fork crossread; do
  python -m "experiments.cale.pivot_${key}_report" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_splice_view > "$OUT/pivot-splice.html"
cmp "$OUT/pivot-splice.html" experiments/cale/pivot-splice.html
node tests/test_cale_pivot_splice_view.cjs
python -m experiments.cale.pivot_splice_cases
python -m pytest -q tests/test_cale_pivot_tap.py tests/test_cale_pivot_splice.py tests/test_cale_pivot_splice_report.py tests/test_cale_pivot_fork.py tests/test_cale_pivot_fork_report.py tests/test_cale_pivot_crossread.py tests/test_cale_pivot_crossread_report.py tests/test_cale_pivot_splice_view.py tests/test_cale_pivot_splice_cases.py
```

For fresh runs use the same checkpoint and packed layers described below. Each process uses one visible GPU and a fixed unpadded batch of 64 sequences. The filter audit checks all six weight digests against the prior report. No separate calibration files are required.

```sh
set -e
umask 077
OUT=$(mktemp -d)
cp experiments/cale/pivot-tap.json "$OUT/"
mkdir "$OUT/unused" "$OUT/pivot-312" "$OUT/pivot-314" "$OUT/pivot-316"
for job in 0 1 2; do
  python -m experiments.cale.pivot_splice_gpu "$OUT/pivot-312" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_fork_gpu "$OUT/pivot-314" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_crossread_gpu "$OUT/pivot-316" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
from pathlib import Path
import json, sys
from experiments.cale import pivot_splice_report, pivot_fork_report, pivot_crossread_report
out = Path(sys.argv[1])
for key, module in zip(("splice","fork","crossread"),(pivot_splice_report,pivot_fork_report,pivot_crossread_report)):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(module.main(out), indent=2, allow_nan=False), file=f)
PY
```

The exploratory counts list one-based example numbers. The cases script checks their overlap against both propagation modes and compares the unmodified choices to alphabetic order. Neither diagnostic changes the declared scoring rule. Comparison families are separate (384, 2,048, 2,048). Check each template's original accuracy, the matched controls and both replications before interpreting a transfer. The last two phases match swap magnitudes only. Their deletion tests measure loss without a matched deletion control.

## State writes and filter coefficients

[Studies 306–311](experiments/cale/PIVOT_STATE.md) isolate which state update conveys a projected value, predict the local readout, and test the corresponding lag in copies of the actual filters. The [offline viewer](experiments/cale/pivot-state.html) covers the first two phases. The filter results are in the report and pivot-tap.json.

The recount uses the environment below and the nine saved shards. Python checks 73,728 first-token decisions across all three phases. Node.js checks both targets of the 49,152 records shown in the viewer.

```sh
set -e
OUT=$(mktemp -d)
for key in state norm tap; do
  python -m "experiments.cale.pivot_${key}_report" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_state_view > "$OUT/pivot-state.html"
cmp "$OUT/pivot-state.html" experiments/cale/pivot-state.html
node tests/test_cale_pivot_state_view.cjs
python -m pytest -q tests/test_cale_pivot_state.py tests/test_cale_pivot_norm.py tests/test_cale_pivot_state_report.py tests/test_cale_pivot_state_view.py tests/test_cale_pivot_value.py tests/test_cale_pivot_vcontrol.py tests/test_cale_pivot_tap.py tests/test_cale_pivot_tap_report.py
```

To repeat the model runs, use the checkpoint and packed layers below. Each job takes one visible GPU. Keep all 64 unpadded rows together. The fourth argument is reserved by the shared runner. These phases save no private calibration arrays.

```sh
set -e
umask 077
OUT=$(mktemp -d)
mkdir "$OUT/unused" "$OUT/pivot-306" "$OUT/pivot-308" "$OUT/pivot-310"
for job in 0 1 2; do
  python -m experiments.cale.pivot_state_gpu "$OUT/pivot-306" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_norm_gpu "$OUT/pivot-308" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_tap_gpu "$OUT/pivot-310" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
from pathlib import Path
import json, sys
from experiments.cale import pivot_state_report, pivot_norm_report, pivot_tap_report
out = Path(sys.argv[1])
for key, module in zip(("state","norm","tap"),(pivot_state_report,pivot_norm_report,pivot_tap_report)):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(module.main(out), indent=2, allow_nan=False), file=f)
PY
```

Each phase uses its own comparison family (640, 512, 384). Read the audit fields alongside the tests. Affected controls that miss a dose threshold remain in the analysis and preclude the corresponding claim. The analytic prediction uses fixed local inputs and concerns the recurrent output before gating. The all-position weight edits also affect subsequent positions and layers.

## Value routing and projection edits

[Studies 300–305](experiments/cale/PIVOT_VALUE.md) divide the value at the third-to-last token by post-convolution destination. They also include matched position and rotation controls, swaps between native trajectories, and rank-one edits to copies of six full V projections. Inspect every score in the [offline viewer](experiments/cale/pivot-value.html). The viewer needs no server or external scripts.

Use the Python environment below. The saved score shards suffice for this recount. The Node.js check visits 73,728 first-token decisions and both scoring targets.

```sh
set -e
OUT=$(mktemp -d)
for pair in value:vsplit vcontrol:vcontrol rank:vrank; do
  mod=${pair%:*}
  key=${pair#*:}
  python -m "experiments.cale.pivot_${mod}_report" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_value_view > "$OUT/pivot-value.html"
cmp "$OUT/pivot-value.html" experiments/cale/pivot-value.html
node tests/test_cale_pivot_value_view.cjs
python -m pytest -q tests/test_cale_pivot_route.py tests/test_cale_pivot_content.py tests/test_cale_pivot_value*.py tests/test_cale_pivot_vcontrol.py tests/test_cale_pivot_rank*.py
```

To run the model again, use the checkpoint and packed layers below. Each invocation uses one visible GPU and all 64 unpadded rows together. Finish all three calibration jobs before starting any weight edits. The private folder must be new and writable. Keep the direction arrays local. Published result files contain their digests.

```sh
set -e
umask 077
OUT=$(mktemp -d)
mkdir "$OUT/private" "$OUT/pivot-300" "$OUT/pivot-302" "$OUT/pivot-304"
for job in 0 1 2; do
  python -m experiments.cale.pivot_value_gpu "$OUT/pivot-300" "$PACKED" "$SOURCE" "$OUT/private" "$job"
  python -m experiments.cale.pivot_vcontrol_gpu "$OUT/pivot-302" "$PACKED" "$SOURCE" "$OUT/private" "$job"
done
for job in 0 1 2; do
  python -m experiments.cale.pivot_rank_gpu "$OUT/pivot-304" "$PACKED" "$SOURCE" "$OUT/private" "$job"
done
python - "$OUT" <<'PY'
from pathlib import Path
import json, sys
from experiments.cale import pivot_value_report, pivot_vcontrol_report, pivot_rank_report
out = Path(sys.argv[1])
for key, module in zip(("vsplit","vcontrol","vrank"),(pivot_value_report,pivot_vcontrol_report,pivot_rank_report)):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(module.main(out), indent=2, allow_nan=False), file=f)
PY
```

Each phase uses its own family (640, 256, 320 respectively), paired wins and strongest-rival margins. The matched control audit permits one float32 step between two reductions of the same reference length. All dose and orientation thresholds are unchanged. Projection edits affect every token of the six selected layers. Passing a routing test alone does not establish unique storage.

## Sender identity and late readers

[Studies 294–299](experiments/cale/PIVOT_ROUTE.md) independently switch the two preceding inputs to the final-token computation. For the third-to-last position, split the last eight readers by interval (span), by attention type (kind) or by projected value versus other input (parts). The earlier read switch and the second-to-last position give four backgrounds. Each phase has two new 96-list panels. Inspect native gates, layer-level pre-repair changes and both directions before interpreting effects.

Rebuild the score summaries from the nine saved shards in the Python environment below. [Inspect the sixteen read settings](experiments/cale/pivot-route.html) offline after downloading the page. Node.js checks all 73,728 first-step decisions.

```sh
OUT=$(mktemp -d)
for key in span kind parts; do
  python -m experiments.cale.pivot_route_report "$key" > "$OUT/pivot-$key.json"
  cmp "$OUT/pivot-$key.json" "experiments/cale/pivot-$key.json"
done
python -m experiments.cale.pivot_route_view > "$OUT/pivot-route.html"
cmp "$OUT/pivot-route.html" experiments/cale/pivot-route.html
node tests/test_cale_pivot_route_view.cjs
python -m pytest -q tests/test_cale_pivot_route*.py tests/test_cale_pivot_last*.py tests/test_cale_pivot_content.py tests/test_cale_trio.py
```

To repeat inference use the source checkpoint and the common pack below. Each job needs one visible GPU. The fourth argument is unused. Keep the 64 unpadded rows together.

```sh
umask 077
OUT=$(mktemp -d)
mkdir "$OUT/pivot-294" "$OUT/pivot-296" "$OUT/pivot-298"
for job in 0 1 2; do
  python -m experiments.cale.pivot_route_gpu "$OUT/pivot-294" "$PACKED" "$SOURCE" "$OUT/unused" "$job" span
  python -m experiments.cale.pivot_route_gpu "$OUT/pivot-296" "$PACKED" "$SOURCE" "$OUT/unused" "$job" kind
  python -m experiments.cale.pivot_content_gpu "$OUT/pivot-298" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_route_report as report
from pathlib import Path
import json, sys
out = Path(sys.argv[1])
for key in ("span", "kind", "parts"):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(report.main(key, out), indent=2, allow_nan=False), file=f)
PY
```

The family size is 512 for each phase, with 256 paired tests per panel. Standard first-token wins and margins over the strongest competitor must both pass. The parts phase also checks that every final query sees every key in each indexed pass and that whole-row endpoints agree. All four repairs restore the output with the corresponding earlier setting, including when the earlier path is closed. These experiments test a signal induced on a fixed intervention background. Natural computation and stored parameters require separate checks.

## Final token reads and repairs

[Studies 290–293](experiments/cale/PIVOT_READS.md) hold the final query fixed during each local intervention. The first phase traces the first three readers in isolation and resets earlier positions after layer 27. The second phase groups all remaining readers into three windows. Different phases use disjoint lists. Report each phase separately.

Rebuild the score summaries from the six saved shards in the Python environment below. [Inspect the eight read settings](experiments/cale/pivot-reads.html) offline after downloading the page. Node.js checks all 49,152 first-step decisions.

```sh
OUT=$(mktemp -d)
for key in last windows; do
  python -m experiments.cale.pivot_last_report "$key" > "$OUT/pivot-$key.json"
done
python -m experiments.cale.pivot_reads_view > "$OUT/pivot-reads.html"
cmp "$OUT/pivot-reads.html" experiments/cale/pivot-reads.html
node tests/test_cale_pivot_reads_view.cjs
python -m pytest -q tests/test_cale_pivot_last*.py tests/test_cale_pivot_reads_view.py
```

To repeat inference use the source checkpoint and the common pack below. Each job needs one visible GPU. The fourth argument is unused. Keep the 64 unpadded rows together.

```sh
umask 077
OUT=$(mktemp -d)
mkdir "$OUT/pivot-290" "$OUT/pivot-292"
for job in 0 1 2; do
  python -m experiments.cale.pivot_last_gpu "$OUT/pivot-290" "$PACKED" "$SOURCE" "$OUT/unused" "$job" last
  python -m experiments.cale.pivot_last_gpu "$OUT/pivot-292" "$PACKED" "$SOURCE" "$OUT/unused" "$job" windows
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_last_report as report
from pathlib import Path
import json, sys
out = Path(sys.argv[1])
for key in ("last", "windows"):
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(report.main(key, out), indent=2, allow_nan=False), file=f)
PY
```

Inspect the native gate and the actual change before restoring the output. Exact state equality during execution and equality of saved scores test the implementation. The key evidence is the paired change on opening or closing a reader, measured in both strict choices and target margin.

## Two boundaries and delimiter order

[Studies 284–289](experiments/cale/PIVOT_SLOTS.md) test an individual head at two locations, then change the character and its order at each boundary. Use the same three shards per phase. The four formats share a list within a phase. The three phases have separate lists. Inspect both native gates and effects before drawing inferences.

With the Python 3.12 environment below and Node.js, check the [offline viewer](experiments/cale/pivot-slots.html) and published scores from the lab root.

```sh
OUT=$(mktemp -d)
python -m experiments.cale.pivot_pair_report > "$OUT/pivot-pair.json"
for key in fixed shift; do
  python -m experiments.cale.pivot_format_report "$key" > "$OUT/pivot-$key.json"
done
python -m experiments.cale.pivot_slots_view > "$OUT/pivot-slots.html"
cmp "$OUT/pivot-slots.html" experiments/cale/pivot-slots.html
node tests/test_cale_pivot_slots_view.cjs
python -m pytest -q tests/test_cale_pivot_pair*.py tests/test_cale_pivot_format*.py tests/test_cale_pivot_slots_view.py
```

With the checkpoint and pack below, run each job with a single visible GPU. Keep the 64-row unpadded batches. The fourth argument is an unused common CLI slot. The original experts are streamed layer by layer. These runs need no direction file.

```sh
umask 077
OUT=$(mktemp -d)
mkdir "$OUT/pivot-284" "$OUT/pivot-286" "$OUT/pivot-288"
for job in 0 1 2; do
  python -m experiments.cale.pivot_pair_gpu "$OUT/pivot-284" "$PACKED" "$SOURCE" "$OUT/unused" "$job"
  python -m experiments.cale.pivot_format_gpu "$OUT/pivot-286" "$PACKED" "$SOURCE" "$OUT/unused" "$job" fixed
  python -m experiments.cale.pivot_format_gpu "$OUT/pivot-288" "$PACKED" "$SOURCE" "$OUT/unused" "$job" shift
done
python - "$OUT" <<'PY'
from experiments.cale import pivot_pair_report as pair, pivot_format_report as fmt
from pathlib import Path
import sys, json
out = Path(sys.argv[1])
for key in ("pair", "fixed", "shift"):
    report = pair.main(out) if key == "pair" else fmt.main(key, out)
    with (out / f"pivot-{key}.json").open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
PY
```

Fixed formatting has no duplicate intervention replay. The shifted design has four duplicate pairs in two aligned layouts. Require exact equality for these replays, including the saved first-step outputs, and numerical partition checks for each edited slice. Count first-token ties as failures. The results do not establish a general token code or an independently deployable circuit.

## Overlapping routes and a fixed signal

[Studies 278–283](experiments/cale/PIVOT_BRANCHES.md) use 576 new four-letter lists across three phases. Each has two panels of 96. Every list is asked in both directions with both Korean phrasings. Keep original misses, preserve the native gate failure in 279 B and report all interventions within their own batches. Inspect the [offline viewer](experiments/cale/pivot-branches.html) locally.

Using the Python 3.12 environment below, replay the first-token scores and verify the viewer without a model.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
for phase in branch message sites; do
  python -m "experiments.cale.pivot_${phase}_report" > "$out/$phase.json"
  cmp "$out/$phase.json" "experiments/cale/pivot-$phase.json"
done
python -m experiments.cale.pivot_dose | cmp - experiments/cale/pivot-dose.json
python -m experiments.cale.pivot_branches_view > "$out/view.html"
cmp "$out/view.html" experiments/cale/pivot-branches.html
node tests/test_cale_pivot_branches_view.cjs
python -m pytest -q tests/test_cale_pivot_branch*.py tests/test_cale_pivot_message*.py tests/test_cale_pivot_sites*.py tests/test_cale_pivot_dose.py tests/test_cale_pivot_spectrum.py
```

For new checkpoint runs, keep the original head screen and projection fingerprints. Use one visible GPU with at least 13.25 GiB free per job. Use a fresh directory. Branch uses the privately reloaded layer-24 columns. Message creates a separate private tensor for each job from WXYZ in prompt A. Require identical hashes across the three jobs. Never publish those tensors. These experiments record the first step only.

```sh
umask 077
OUT=$(mktemp -d)
python -m experiments.cale.pivot_projection "$SOURCE" "$PACKED" "$OUT/archive"
mkdir "$OUT/pivot-278" "$OUT/pivot-280"
for job in 0 1 2; do
  python -m experiments.cale.pivot_branch_gpu "$OUT/pivot-278" "$PACKED" "$SOURCE" "$OUT/archive" "$job"
  python -m experiments.cale.pivot_message_gpu "$OUT/pivot-280" "$PACKED" "$SOURCE" "$OUT/directions" "$job"
done
python -m experiments.cale.pivot_spectrum "$OUT/archive" "$OUT/directions" > "$OUT/pivot-spectrum.json"
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_branch_report, pivot_message_report
out = Path(sys.argv[1])
for name, module in (("branch", pivot_branch_report), ("message", pivot_message_report)):
    with (out / f"pivot-{name}.json").open("x") as f:
        print(json.dumps(module.main(out), indent=2, allow_nan=False), file=f)
PY
```

Compare the native gates and per-item failures before interpreting changes across hardware or batch configurations. The two backgrounds in 278–279 differ in other attention reads. Diminishing gains alone do not establish an active compensation mechanism.

### Two sites and one column

Studies 282 and 283 add 192 new lists to test the two newline positions and column 406. Use the private direction files produced by the message run above. The protocol requires the original calibration digest. Each document's last seven token IDs and decoded marker sequence must match. For a different checkpoint, tokenizer or direction, use a new study identity.

```sh
mkdir "$OUT/pivot-282"
cp "$OUT/archive/private-columns.safetensors" "$OUT/directions/"
for job in 0 1 2; do
  python -m experiments.cale.pivot_sites_gpu "$OUT/pivot-282" "$PACKED" "$SOURCE" "$OUT/directions" "$job"
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from experiments.cale import pivot_sites_report
out = Path(sys.argv[1])
with (out / "pivot-sites.json").open("x") as f:
    print(json.dumps(pivot_sites_report.main(out), indent=2, allow_nan=False), file=f)
PY
```

The 280–281 dose summary is explicitly post hoc. Do not treat it as a new replication. The spectrum describes the single calibration example. Message projections and physical column removal are separate interventions.

## Timing and single-head tests

Studies 271–277 test the first answer token on paired Korean left and right instructions. Each of three confirmation phases uses two independent sets of 96 lists. Both phrases use every list. The screen in 273 reuses six lists. See the [results and limits](experiments/cale/PIVOT_TIMING.md). Keep the original errors, both directions, both phrases, failed comparisons and recovery checks.

Use the Python 3.12 environment described below. Regenerate the reports from the released scores. The offline viewer needs no model.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
for phase in timing headscan subset block; do
  python -m "experiments.cale.pivot_${phase}_report" > "$out/$phase.json"
  cmp "$out/$phase.json" "experiments/cale/pivot-$phase.json"
done
python -m experiments.cale.pivot_timing_view > "$out/timing.html"
cmp "$out/timing.html" experiments/cale/pivot-timing.html
node tests/test_cale_pivot_timing_view.cjs
python -m pytest -q tests/test_cale_pivot*.py
```

For a fresh run use the checkpoint and packed files below. Keep the released input identities, timing and head rankings under experiments/cale as fixed references. The workers check their prerequisites there. Use one visible GPU per job with at least 13.25 GiB free. Run one job at a time per device. The private directory holds checkpoint tensors. Keep it out of Git.

```sh
umask 077
OUT=$(mktemp -d)
PRIVATE="$OUT/archive"
python -m experiments.cale.pivot_projection "$SOURCE" "$PACKED" "$PRIVATE"
cp experiments/cale/pivot-timing.json experiments/cale/pivot-headscan.json "$OUT/"
for pair in 271-timing 273-headscan 274-subset 276-block; do
  study=${pair%-*}
  phase=${pair#*-}
  mkdir "$OUT/pivot-$study"
  for job in 0 1 2; do
    python -m "experiments.cale.pivot_${phase}_gpu" "$OUT/pivot-$study" "$PACKED" "$SOURCE" "$PRIVATE" "$job"
  done
  python - "$phase" "$OUT" > "$OUT/replay-$phase.json" <<'PY'
import importlib, json, sys
from pathlib import Path
module = importlib.import_module(f"experiments.cale.pivot_{sys.argv[1]}_report")
print(json.dumps(module.main(Path(sys.argv[2])), indent=2, allow_nan=False))
PY
done
```

Keep replay results separate. Identical results on other accelerators are not assumed. Compare the projected block identity and the recovered scores before interpreting any effect.

## Receiver factorial

Studies 269 and 270 use 192 new lists. Each Korean prompt asks for the uppercase letter at the left or right end of a four-item list. The changed list states at layer 19 remain in place. Test linear and full attention reads under two backgrounds, controlling for seven delimiters. The whole-vocabulary first-step endpoint is scored separately in each direction. The joint receiver test failed in 270. Retain all five failed comparisons. The [receiver profile](experiments/cale/pivot-receiver-audit.json) also reuses 265 and 266 for an exploratory comparison. It adds no new trials. See the [results](experiments/cale/PIVOT_FACTOR.md).

Use Python 3.12 and the same environment as for 261–268 below. Regenerate the CPU reports from the released scores.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.pivot_factor_report
python -m experiments.cale.pivot_receiver_audit
python -m pytest -q tests/test_cale_pivot_factor*.py tests/test_cale_pivot_receiver_audit.py
```

For a fresh checkpoint run, configure PACKED and SOURCE as below. Use one visible GPU with at least 13.25 GiB free. The fourth path is a compatibility argument. The factor report accepts Path(OUT) for a new run. The exploratory audit checks the original score hashes for both studies.

```sh
umask 077
OUT=$(mktemp -d)
mkdir "$OUT/pivot-269"
for job in 0 1 2; do
  python -m experiments.cale.pivot_factor_gpu "$OUT/pivot-269" "$PACKED" "$SOURCE" "$OUT" "$job"
done
```

## Directional reads and a scalar intervention

Studies 261–268 use 768 fresh lists in four disjoint pairs of cohorts. They preserve all native errors. Each condition competes against the whole vocabulary at the first output position. Study 263 and 264 lexical variants share lists. Compare each group separately. See the [Korean results](experiments/cale/PIVOT_PATH.md) and [offline viewer](experiments/cale/pivot.html). Open the downloaded HTML in a browser. The viewer has no network dependencies.

### Audit scores on CPU

Use Python 3.12 with `requirements.txt`. The tests reproduce the counts, corrected bounds and decisions. Node.js is needed only for the viewer interaction test.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for study in relay dial edge writer; do
  python -m "experiments.cale.pivot_${study}_report"
done
python -m pytest -q tests/test_cale_pivot*.py
python -m experiments.cale.pivot_figure > reproduced.html
cmp reproduced.html experiments/cale/pivot.html
node tests/test_cale_pivot_viewer.cjs
```

The four pairs test different interventions. Keep the failed joint tests and lexical variant. The 265/266 reads start from an already altered post-list state at layer 19. The all-position input reruns reconstruct the layer-19 and layer-27 reference conditions exactly. They do not certify a unique mediator. The one-coordinate writer did not meet its joint threshold in study 268. Do not count this vector as a certified independent skill.

### Recompute with the checkpoint

Use the matching BF16 checkpoint in `SOURCE`, the packed trunk and tokenizer in `PACKED`, and the GPU environment below. Choose one visible GPU with at least 13.25 GiB free per job. Use a fresh output directory and run all three shards per phase. These four workers accept the shared folder argument for CLI compatibility and do not load the older component bank. The calibration prompt and fingerprint are fixed. Changes in the numerical environment can invalidate exact checks. Keep any new model-derived tensors outside the repository.

```sh
umask 077
OUT=$(mktemp -d)
for spec in 261-relay 263-dial 265-edge 267-writer; do
  phase=${spec#*-}
  dir="$OUT/pivot-${spec%-*}"
  mkdir "$dir"
  for job in 0 1 2; do
    python -m "experiments.cale.pivot_${phase}_gpu" "$dir" "$PACKED" "$SOURCE" "$OUT" "$job"
  done
done
```

Pass `Path(OUT)` to each report's `main` to score the new shards. The last worker also writes a private direction and scalar intercept inside its output directory. Share numeric reports only. Keep the private safetensors and checkpoint local.

## Endpoint signals and component screens

Studies 251 and 252 varied source and destination labels. Study 254 identified three sets of expert channels and one projection edit. The 255 screen used existing problems across ten tasks. No combination passed its registration criteria. Studies 256–259 used unforced vocabulary scores to test the selection of one letter from four. Only the Korean prompts cleared both native panels. Read [the interpretation and its limits](experiments/cale/PIVOT.md) before treating any change as a transferable skill.

### CPU replay

From `labs/circuit_library` use Python 3.12 and the dependencies in `requirements.txt`. Limit numerical libraries to one thread on shared machines. The reports print JSON to standard output. The regression tests compare the reconstructed summaries to the checked-in evidence, including every native miss.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.crossing_data
python -m experiments.cale.crossing_report --physical
python -m experiments.cale.shelf_report
python -m experiments.cale.pivot_report
python -m experiments.cale.pivot_gate
python -m experiments.cale.pivot_readout
python -m experiments.cale.pivot_sensitivity
python -m pytest -q tests/test_cale_crossing*.py tests/test_cale_shelf*.py tests/test_cale_pivot*.py
```

The 251/252 position arms and study 253 were not run. Keep the physical-only flag. The 255 materialized question set is the canonical input for score checks. The branch includes numeric first-step scores for the alphabet and the top two vocabulary IDs, together with hash-bound plans. No token sequence was generated for the endpoint trials.

### Model replay limits

Exact GPU reruns require the original BF16 checkpoint, the packed trunk, the original matched channel bank from `specificity-3` and the private calibration tensors required by `readmap_gpu.calibrated`. The weight bundles and private tensors are excluded. A CPU audit can verify the archived outcomes and controls. Rebuilding the interventions requires these additional artifacts or a separately versioned replication. Keep a fresh output directory and never replace the checked-in hashes to make a new run pass.

With these dependencies already present, set `SOURCE`, `PACKED`, `HISTORY` and a fresh `OUT`. Use one visible GPU per worker. Run each of the three shards exactly once per phase. The path phase validates all native shards against the frozen reference before running. Study 260 uses the same Korean lists and requires the exact study 259 score hashes. It is a batch sensitivity check. Count each list once. A new platform can change BF16 results and fail that check.

```sh
mkdir -p "$OUT/pivot-256" "$OUT/pivot-257" "$OUT/shelf-255"
python -m experiments.cale.shelf_pack "$HISTORY" "$SOURCE" "$OUT/shelf-254"
for job in 0 1 2; do
  for wave in 0 1 2; do
    python -m experiments.cale.shelf_gpu "$OUT/shelf-255" "$PACKED" "$SOURCE" "$OUT/shelf-254" "$job" "$wave"
  done
  python -m experiments.cale.pivot_gpu "$OUT/pivot-256" "$PACKED" "$SOURCE" "$OUT/shelf-254" "$job"
  python -m experiments.cale.pivot_native_gpu "$OUT/pivot-257" "$PACKED" "$SOURCE" "$OUT/shelf-254" "$job"
done
for job in 0 1 2; do
  python -m experiments.cale.pivot_path_gpu "$OUT/pivot-257" "$PACKED" "$SOURCE" "$OUT/shelf-254" "$job"
done
for job in 0 1 2; do
  python -m experiments.cale.pivot_joint_gpu "$OUT/pivot-257" "$PACKED" "$SOURCE" "$OUT/shelf-254" "$job"
done
```

To audit newly generated scores, call the report modules' `main(Path(...))` with the fresh output root. The default root always refers to the published reference scores.

## GPU environment

Run from `labs/circuit_library` in a Python 3.12 virtual environment. The reference system had four 48 GB L40S cards, PyTorch 2.9.1+cu128 and Transformers 5.27.0. Install an appropriate PyTorch build for your platform. The original run used the following versions. These are research dependencies and may require the same package distribution channel as the original environment.

```sh
python -m pip install -r requirements-gpu.txt
python -m pytest -q tests
```

Use a separate work directory for each fresh run. The pinned [Qwen model](https://huggingface.co/Qwen/Qwen4-35B-A3B) has its own terms and requires approximately 114 GB of disk space before intermediates. Keep the original snapshot and tokenizer-compat layout. The following commands fetch it explicitly and switch to local files for verification.

```sh
REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
hf download Qwen/Qwen4-35B-A3B --revision "$REV" --local-dir "models/Qwen4-35B-A3B/$REV"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m experiments.cale.verify_snapshot
python -m experiments.cale.preflight --root . --device cpu
```

The [manifest](manifest.json) contains file sizes, Git blob IDs and large-file SHA-256 digests. The verifier checks the snapshot and tokenizer before recording local readiness. A partial download should fail verification.

## Cross-domain test

This study has fresh calibration sets and can run independently of studies 1–3. Set aside the entire four-GPU configuration for a full evaluation. The reference run took about 54 minutes. The placement check requires at least 29, 43, 29 and 29 GiB free on the four visible devices respectively.

```sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
python -m experiments.cale.cross_domain --freeze
python -m experiments.cale.cross_domain
python -m experiments.cale.cross_audit --brief
python -m experiments.cale.cross_audit > results/cross-domain-4/audit.json
python -m experiments.cale.cross_audit --items-csv > results/cross-domain-4/items.csv
python -m experiments.cale.circuit_library results/cross-domain-4/masks.zip --from-results results/cross-domain-4
```

Inspect `results/cross-domain-4/plan.json` before starting the run. Use `python -m experiments.cale.cross_audit --partial --brief` while it runs. A finished study refuses to overwrite its completion marker. The fresh archive will reflect its own plan hash.

## Earlier studies

Run the following sequence in another clean setup after verifying the checkpoint. Geometry uses one visible GPU for collection. Study three intentionally checks the original calibration digest. A different numerical result requires a separately documented replication.

```sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
python -m experiments.cale.full
python -m experiments.cale.audit results/full-1000
CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.geometry
python -m experiments.cale.paired --freeze
python -m experiments.cale.paired
python -m experiments.cale.paired_audit --brief
python -m experiments.cale.allocation --freeze
python -m experiments.cale.allocation
python -m experiments.cale.allocation_audit --brief
```

Regenerated outputs can vary across CUDA kernels, library versions and hardware. Keep the original evidence intact when reporting differences.


## Sparse edits and composition

After the packed run, follow [the WSP protocol](WSP.md#reproduction) for the paired experiment and the independent cue follow-up. Run the CPU check with `python -m experiments.cale.wsp_library evidence`.

## Stages 9–15

Follow [the 1,000-item protocol](LIBRARY.md#run-from-an-existing-study) to prepare the controls, evaluate the independent reader and reproduce the batch checks. Run `python -m experiments.cale.lab_verify evidence` to recalculate the scores on CPU.

## Stage 16

Use the [30-seed replication](REPLICATION.md#reproduce-on-gpu) to run an independent panel with the original, packed, arithmetic and prior random controls. The CPU command `python -m experiments.cale.replication_report evidence` reconstructs every mask and the paired confidence intervals.

## Paired choices

[Research questions](experiments/cale/RESEARCH_PLAN.md) · [201–203](experiments/cale/FLANK.md) · [204–205](experiments/cale/CARRY.md)

Run these checks from `labs/circuit_library` with the CPU requirements installed. The commands rebuild the selection, native gates and paired statistics from the published scores. Use Node.js for the two offline HTML checks. If the bytes differ, check NumPy and BLAS rounding as well as the inputs.

```sh
set -e
python -m experiments.cale.flank_baseline screen | cmp - experiments/cale/flank-selection.json
python -m experiments.cale.flank_repeat grade | cmp - experiments/cale/flank-repeat.json
python -m experiments.cale.flank_baseline | cmp - experiments/cale/flank-native.json
python -m experiments.cale.flank_report | cmp - experiments/cale/flank-audit.json
python -m experiments.cale.flank_exposure | cmp - experiments/cale/flank-exposure.json
python -m experiments.cale.carry_data | cmp - experiments/cale/carry-native.json
python -m experiments.cale.carry_report | cmp - experiments/cale/carry-audit.json
python -m experiments.cale.carry_endpoint | cmp - experiments/cale/carry-endpoint.json
python -m experiments.cale.match_data | cmp - experiments/cale/match-native.json
node tests/cale_flank_viewer.cjs
node tests/cale_carry_viewer.cjs
python -m experiments.cale.match_report | cmp - experiments/cale/match-audit.json
python -m experiments.cale.match_factor | cmp - experiments/cale/match-factor.json
python -m experiments.cale.match_transitions | cmp - experiments/cale/match-transitions.json
python -m experiments.cale.match_context | cmp - experiments/cale/match-context.json
node tests/cale_match_viewer.cjs
python -m experiments.cale.recombine_data | cmp - experiments/cale/recombine-native.json
```

[Studies 206 and 207](experiments/cale/MATCH.md) include 144 trial files. The transition intersection is descriptive. The [number-context comparison](experiments/cale/MATCH_CONTEXT_PLAN.md) was defined after inspecting 206 and before inspecting the 207 directional aggregates. The [layer 24 decomposition](#layer-24-additions) reuses the same items.

### Fresh GPU trials for 206 and 207

Use the pinned snapshot in `SRC` and prepare the shared trunk in `RUN/55-blend` following the [export procedure](PACKED.md). The runners stream the original BF16 expert weights from `SRC` at each layer. Each job processes batches of eight on one GPU. This example serializes the three jobs. Run the final loop only after confirming the native gate for both groups.

```sh
set -e
mkdir -p results
batch=$(mktemp -d results/paired.XXXXXXXX)
for d in match-206a match-206b match-207a match-207b; do
  mkdir "$batch/$d"
  cp "experiments/cale/$d/rules.json" "experiments/cale/$d/predictions.json" "$batch/$d/"
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.match_native "$batch/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
python - "$batch" <<'GATES'
import json
import sys
from pathlib import Path
from experiments.cale import match_data, match_plan
match_plan.ROOT = Path(sys.argv[1])
gates = match_data.native()
(match_plan.ROOT / "match-native.json").write_text(json.dumps(gates, indent=2))
print({k: v["pass"] for k, v in gates.items()})
if not all(item["pass"] for item in gates.values()):
    raise SystemExit("Native checks failed")
GATES
```

```sh
for d in match-206a match-206b match-207a match-207b; do
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.match_gpu "$batch/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
```

Once all 144 trial files are present, recompute the joint test. The loader checks pairing, file references, placement controls and full restoration before accepting the scores.

```sh
python - "$batch" <<'AUDIT'
import json
import sys
from pathlib import Path
from experiments.cale import match_plan, match_report
match_plan.ROOT = Path(sys.argv[1])
result = match_report.build()
(match_plan.ROOT / "match-audit.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
print(json.dumps(result["joint"], indent=2))
AUDIT
```

Each file records A–D scores, control distances, input references and timings. Compare scores and paired effects across new executions. Wall times and hashes of files containing wall times may vary. Keep independent trials separate from this snapshot.

## Layer 24 additions

The [protocol](experiments/cale/write24-plan.json) requires a positive path decision in both cohorts. At the two labels, independently select the original or edited residual input R, realized attention addition A and realized expert addition E. Evaluate all eight sums in the original order. The remaining positions stay native at the output of layer 24. These are controlled substitutions of values from two runs. A and E are held fixed when R changes.

Run these checks against the published scores without loading the model. The first rebuilds the parent audit, verifies all four logits at both endpoints for all four layouts and checks the 52 contrasts. The [four-context check](experiments/cale/write24-context-plan.json) is descriptive. Its design followed the 206 summary and preceded inspection of the 207 decomposition.

```sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.write24_report | cmp - experiments/cale/write24-audit.json
python -m experiments.cale.write24_context | cmp - experiments/cale/write24-context.json
python -m experiments.cale.write24_figure | cmp - experiments/cale/write24.html
node tests/cale_write24_viewer.cjs
```

To repeat the interventions, first complete the paired GPU trials above. Keep the new parent audit and score files together in the same fresh `batch` directory. Abort if either parent path fails. The CPU check with synthetic inputs exercises the actual layer weights.

```sh
python -m experiments.cale.write24_cpu "$SRC" | cmp - experiments/cale/write24-cpu.json
cp experiments/cale/write24-plan.json experiments/cale/write24-context-plan.json "$batch/"
for d in match-206a match-206b match-207a match-207b; do
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.write24_gpu "$batch/$d" "$batch" "$RUN/55-blend" "$SRC" "$j"
  done
done
python - "$batch" <<'ADDITIONS'
import json
import sys
from pathlib import Path
from experiments.cale import match_plan, write24_context, write24_report
root = match_plan.ROOT = Path(sys.argv[1])
for name, module in [("audit", write24_report), ("context", write24_context)]:
    obj = module.build()
    with (root / f"write24-{name}.json").open("x") as target:
        print(json.dumps(obj, allow_nan=False, separators=(",", ":")), file=target)
    print(name, obj.get("joint", obj.get("primary")))
ADDITIONS
```

## Question crossover

Studies 208 and 209 distinguish a copied answer from a choice made under the receiver's question. [Read the four alternatives](experiments/cale/RESEARCH_PLAN.md#완성된-답을-옮기는가-새-글자를-원래-질문에-적용하는가). The [predictions](experiments/cale/recombine_plan.py) were specified after looking at 206. They do not modify the earlier tests. For each cohort, require all 32 native cells to have at least 72 of 96 unique correct winners. Every paired comparison must have at least 64 of 96 jointly correct. Both margin and signed choice must also pass the panel and resampling gates. Stop on failure in either cohort.

Use the same pinned `SRC` and trunk from the preceding protocol. Keep the 12 native files and then run all 72 intervention files in a new directory. This example runs the jobs serially. Never combine shards from different runs.

```sh
set -e
mkdir -p results
batch=$(mktemp -d results/crossover.XXXXXXXX)
for d in recombine-208a recombine-208b recombine-209a recombine-209b; do
  mkdir "$batch/$d"
  cp "experiments/cale/$d/rules.json" "experiments/cale/$d/predictions.json" "$batch/$d/"
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.recombine_native "$batch/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
python - "$batch" <<'GATES'
import json
import sys
from pathlib import Path
from experiments.cale import recombine_data, recombine_plan
recombine_plan.ROOT = Path(sys.argv[1])
gates = recombine_data.native()
(recombine_plan.ROOT / "recombine-native.json").write_text(json.dumps(gates, indent=2, allow_nan=False) + "\n")
print({k: v["pass"] for k, v in gates.items()})
if not all(v["pass"] for v in gates.values()):
    raise SystemExit("Native checks failed")
GATES
for d in recombine-208a recombine-208b recombine-209a recombine-209b; do
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.recombine_gpu "$batch/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
python - "$batch" <<'AUDIT'
import json
import sys
from pathlib import Path
from experiments.cale import recombine_plan, recombine_report
recombine_plan.ROOT = Path(sys.argv[1])
result = recombine_report.build()
(recombine_plan.ROOT / "recombine-audit.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
print(result["joint"]["placements"]["live_fixed"])
AUDIT
```

The reference flips only the transplanted pair, keeping the receiver's question. A margin compares that answer with its strongest competitor. Block preference instead compares the original answer with its strongest competitor. The 112 contrasts retain all 96 lists. Each list contributes 32 cells, averaged before resampling. Results for each queried pair must agree with pooled tests in both cohorts under ordinary and fixed final expert evaluation. Prefix locking is a separate sensitivity check. The 90% preservation test uses a stricter subset where the receiver, reference and donor were all correct. The output also gives the actual count of reversals where both blocking and keeping behaved as predicted.

### Published crossover checks

Use the recorded scores in this checkout for the following CPU checks. The 72 trial files preserve all four candidate scores, controls, positions by ID, and replay diagnostics. No generated text or hidden-state arrays are needed. The signed comparison uses 96 lists per cohort and four stratified panels. In study 209 the crossover test passed for both placements, but the first-slot A to B change succeeded on only 10 of 384 attempts. The separate [joint requirement](experiments/cale/CORNERS.md) missed the preregistered 90% bound. Its first-slot point estimate was 363/384. The eight-way calculation uses previously analyzed 206 and 207 and is exploratory.

```sh
python -m experiments.cale.recombine_report | cmp - experiments/cale/recombine-audit.json
python -m experiments.cale.recombine_joint | cmp - experiments/cale/recombine-joint.json
python -m experiments.cale.recombine_order | cmp - experiments/cale/recombine-order.json
python -m experiments.cale.corners_report | cmp - experiments/cale/corners.json
python -m experiments.cale.split_context | cmp - experiments/cale/split-context.json
python -m experiments.cale.recombine_figure --panels 4 | cmp - experiments/cale/recombine.html
python -m experiments.cale.split_context_figure | cmp - experiments/cale/split-context.html
node tests/cale_recombine_viewer.cjs
node tests/cale_split_context_viewer.cjs
```

The offline viewers expose all four logits and the counterexamples. The JavaScript checks independently locate each row by ID in the published trial files. The two-position route test and a successful natural relabelling test are distinct. The observed asymmetry limits generalization to new prompts.

## Git provenance

The [public input manifest](evidence/match-inputs.json) covers 382 Python modules and 20 files across four native panels at commit `433456d`. To verify those exact files, run the first command at `c31a2e0`. The [secondary analysis](experiments/cale/match-factor-plan.json) adds one source module. Verify the [403-file manifest](evidence/match-factor-inputs.json) with the second command at revision `8542808`. The manifest rejects any extra Python source in this directory.

```sh
# At c31a2e0
python -m experiments.cale.git_run verify evidence/match-inputs.json
# At 8542808
python -m experiments.cale.git_run verify evidence/match-factor-inputs.json
python -m experiments.cale.match_factor plan | cmp - experiments/cale/match-factor-plan.json
```

To reproduce the full test count, install the GPU requirements including PyTorch, prepare the three files in `LOOPED_MAZE_DIR` as described in the [maze protocol](experiments/cale/LOOPED_WSP.md#재현), then run `CUDA_VISIBLE_DEVICES="" python -m pytest -q -rs tests`. The test suite runs without GPU inference. See the [verification record](experiments/cale/RESEARCH_PLAN.md#재현-검사-기록).

From `labs/circuit_library`, bind the current Python sources and the four native panels to the current commit before a rerun. The command checks both staged and unstaged changes. Each named panel must contain committed rules, predictions and all three original score shards. Output trials are excluded. Put new results in separate folders and commit only the reviewed evidence after the checks above.

```sh
set -e
mkdir -p results
python -m experiments.cale.git_run freeze match-206a match-206b match-207a match-207b > results/inputs.json
python -m experiments.cale.git_run verify results/inputs.json
```

Keep the manifest with the run. To verify it later, use the recorded revision or a descendant with the same Python files and inputs. The manifest covers this checkout and excludes external weights, packages and hardware. It cannot prove when a historical run occurred. Record result commits separately and compare the remote branch tip with the intended local commit after publication.

[LoopedWSP](experiments/cale/LOOPED_WSP.md) provides a separate CPU check using the research team's public weights and source data. Only the analysis, predictions, results and offline viewers are included here. The [timing review](experiments/cale/WSP_REVIEW.md) is a calculation from public records.

## Input tables

The [plan](experiments/cale/lexical-plan.json) uses the same lists as 208 and 209. Fix row addresses from the first eight inputs of 280340. Retain the output head and apply each row exchange globally without changing input IDs. The [CPU record](experiments/cale/lexical-cpu.json) checks the actual token and n-gram lookup addresses against raw rows. The [second check](experiments/cale/lexical-replay.json) verifies every BF16 lookup output against the paired native prompt and verifies undo. These checks do not score the decoder.

The first two commands need no model. Rerun the last two in Bash with the same source and trunk as above. Only the last line contains the JSON record.

```sh
set -eo pipefail
python -m experiments.cale.lexical_plan | cmp - experiments/cale/lexical-plan.json
python -c 'from experiments.cale.lexical_report import certificate; print(certificate())'
CUDA_VISIBLE_DEVICES="" python -m experiments.cale.lexical_cpu "$RUN/55-blend" "$SRC" | tail -n 1 | cmp - experiments/cale/lexical-cpu.json
CUDA_VISIBLE_DEVICES="" python -m experiments.cale.lexical_lookup "$RUN/55-blend" "$SRC" | tail -n 1 | cmp - experiments/cale/lexical-replay.json
```

The decoder scores are now included. Both cohorts passed the weight and aggregate path comparisons. Changing both input tables reproduced the natural reference logits exactly. In 209, the stricter joint path criterion held for 225 of 1,523 reversals in the first pair and 1,291 of 1,514 in the second. The [separate pattern test](experiments/cale/lexical-corners.json) failed its matched controls. Reproduce these measurements on CPU from the recorded inputs and scores.

```sh
python -m experiments.cale.lexical_report | cmp - experiments/cale/lexical-report.json
python -m experiments.cale.lexical_routes | cmp - experiments/cale/lexical-routes.json
python -m experiments.cale.lexical_corners | cmp - experiments/cale/lexical-corners.json
```

For a fresh decoder run, preserve the published score files. Use a fresh directory with copies of the exact native references. Each of the 12 jobs produces two files. The smoke test writes no trial files.

```sh
set -e
mkdir -p results
out=$(mktemp -d results/lexical.XXXXXXXX)
cp experiments/cale/lexical-{plan,cpu,replay}.json experiments/cale/recombine-native.json "$out/"
for d in recombine-208a recombine-208b recombine-209a recombine-209b; do
  mkdir "$out/$d"
  cp "experiments/cale/$d/"{rules,predictions,plain-0,plain-1,plain-2}.json "$out/$d/"
done
CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.lexical_gpu "$out/recombine-208a" "$out" "$RUN/55-blend" "$SRC" 0 --smoke
for d in recombine-208a recombine-208b recombine-209a recombine-209b; do
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.lexical_gpu "$out/$d" "$out" "$RUN/55-blend" "$SRC" "$j"
  done
done
python - "$out" <<'WEIGHTS'
import json
import sys
from pathlib import Path
from experiments.cale import lexical_report, recombine_plan
root = recombine_plan.ROOT = Path(sys.argv[1])
audit = lexical_report.build()
with (root / "lexical-audit.json").open("x") as f:
    print(json.dumps(audit, allow_nan=False, separators=(",", ":")), file=f)
print(audit["joint"])
WEIGHTS
```

Attribute an input effect only if both cohorts pass the 48 weight comparisons and all joint-vs-natural scores match. Test the 28 mediation comparisons separately. A token-only edit and an n-gram-only edit on its peer are paired. The two physical pairs also differ in position, letters and tokenization. Even successful edits would not locate the computation that selects the requested number.

## Token positions after the labels

Studies 210 and 211 use four new seeds. The two cohorts each contain 96 lists and 32 rows per list. The primary comparison fixes the first slot and AB order, four rows per list. The remaining slots and orderings are reported separately. The two final-expert conditions reuse the same input rows. See [the protocol and limitations](experiments/cale/SPAN.md) and the [offline viewer](experiments/cale/span.html).

With Python 3.12 and NumPy, recompute the results from the published scores. The final line runs a separate Node.js check of every score available to the browser.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.span_data | cmp - experiments/cale/span-native.json
python -m experiments.cale.span_report | cmp - experiments/cale/span-audit.json
python -m experiments.cale.span_reciprocal | cmp - experiments/cale/span-reciprocal.json
python -m experiments.cale.span_terms | cmp - experiments/cale/span-terms.json
python -m experiments.cale.span_joint | cmp - experiments/cale/span-joint.json
python -m experiments.cale.span_figure | cmp - experiments/cale/span.html
python -m pytest -q tests/test_cale_span*.py tests/test_cale_boundary_probe.py
node tests/cale_span_viewer.cjs
```

A new GPU run requires the packed common weights and the original BF16 experts described above. Use a clean work directory. Copy only the design files at first. The untouched references for both cohorts must qualify before interventions. Run each shard with one visible GPU.

```bash
set -euo pipefail
mkdir -p results
out=$(mktemp -d results/span.XXXXXXXX)
for d in span-{210,211}{a,b}; do
  mkdir "$out/$d"
  cp experiments/cale/"$d"/{rules,predictions}.json "$out/$d/"
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.span_native "$out/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
python -m experiments.cale.span_data "$out" > "$out/span-native.json"
for d in span-{210,211}{a,b}; do
  for j in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.span_gpu "$out/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
cp experiments/cale/{span-joint-plan.json,span-reciprocal-plan.json,span_view.html.in} "$out/"
python - "$out" <<'PY'
import json
import sys
from pathlib import Path
from experiments.cale import span_report, span_joint, span_figure, span_terms, span_reciprocal
root = Path(sys.argv[1])
for name, module in (("span-audit", span_report), ("span-joint", span_joint), ("span-terms", span_terms)):
    with (root / (name + ".json")).open("x") as f:
        print(json.dumps(module.report(root), indent=2, allow_nan=False), file=f)
with (root / "span-reciprocal.json").open("x") as f:
    print(json.dumps(span_reciprocal.report_all(root), indent=2, allow_nan=False), file=f)
with (root / "span.html").open("x") as f:
    f.write(span_figure.build(root))
PY
```

The baseline, singleton swaps, combined swaps, direction controls, layer 24 path interventions and restorations are original measurements. The separate conjunction counts were specified after the native baseline and before inspecting intervention results. The additive and pairwise diagnostics were specified during the second half of study 210. They do not change the primary gates. The secondary slot comparison was formulated on 210 and frozen before reading 211. Only 211 tests that prediction. The public upload followed the run.

The separate [boundary check](experiments/cale/boundary_probe.py) reuses calibration inputs from 210a. It only exercises the pinned tokenizer. Use the same GPU environment with the GPU disabled.

```sh
CUDA_VISIBLE_DEVICES="" python -m experiments.cale.boundary_probe "$RUN/55-blend" | tail -n 1 | cmp - experiments/cale/boundary-probe.json
```

## Matched token boundaries

Run from this directory. The [Korean report](experiments/cale/SPACING.md) and [offline explorer](experiments/cale/single.html) distinguish natural choices, activation edits and same-input batch controls. The three stages used the same Qwen4 checkpoint, original experts, and four next-letter logits. A tie is a separate outcome. For a CPU replay use the commands under the final heading of the report. The last command checks the embedded scores against each original shard with Node.js.

### Study order

1. Calibration reused 12 lists from 210a and crossed every label permutation with two slots and six input forms. The pilot checks each spelling and each unordered front pair. It provides no independent evidence.
2. Studies 212 and 213 used 192 unseen lists. Both failed the original native gate. Preserve the negative results in [spacing-native.json](experiments/cale/spacing-native.json). Do not collect interventions on them. The [BD diagnosis](experiments/cale/spacing-failures.json) motivated a paired prediction.
3. Studies 214 and 215 used another 192 lists. The transfer test kept five forms, including a separate 94-token reference. The diagnostic crossed four letter pairs and both orders with four forms of the same 95-token text on the same lists. They share some prompts. The diagnostic does not contribute any activation edits. Check [single-native.json](experiments/cale/single-native.json) before running the latter.
4. [Batch controls](experiments/cale/companions_plan.py) followed the discovery that some duplicate prompts changed winners in different batches. Interpret these controls as repeated measurements. The additional [slot and order decomposition](experiments/cale/single_partition.py) is descriptive. Both were specified during acquisition of the activation edits. An additional [first closing bracket contrast](experiments/cale/single-bracket-plan.json) was fixed after reading 214 and before inspecting the intervention scores of 215. Only 215 tests it. The public upload followed the run.

### Fresh scores with the same checkpoint

The original software environment, GPU, packed input weights at `$RUN/55-blend` and full source model at `$SRC` are described above. Use a clean output directory. Retain batch size, row order, absence of padding and intact shard IDs. In particular, do not pass alternate tokens through a decode/re-encode round trip. Keep each process on a single GPU with sufficient free memory. Run the following in Bash. On a different stack native outcomes may differ, in which case apply the original gates and keep the new raw records separate.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p results
out=$(mktemp -d results/boundaries.XXXXXXXX)
mkdir "$out/spacing-pilot"
for j in 0 1 2; do
  python -m experiments.cale.spacing_native "$out/spacing-pilot" "$RUN/55-blend" "$SRC" "$j" --pilot
done
python - "$out" <<'PY'
import sys
from pathlib import Path
from experiments.cale import full, spacing_pilot
root = Path(sys.argv[1])
r = spacing_pilot.report(root / "spacing-pilot")
full.dump(root / "spacing-pilot.json", r)
if not r["pass"]:
    raise SystemExit("Pilot not qualified")
PY
for d in spacing-{212,213}{a,b} single-{214,215}{a,b}; do
  mkdir "$out/$d"
  cp experiments/cale/"$d"/{rules,predictions}.json "$out/$d/"
  args=()
  if [[ $d = single-* ]]; then args=(--single); fi
  for j in 0 1 2; do
    python -m experiments.cale.spacing_native "$out/$d" "$RUN/55-blend" "$SRC" "$j" "${args[@]}"
  done
done
python -m experiments.cale.spacing_data "$out" > "$out/spacing-native.json"
python -m experiments.cale.single_data "$out" > "$out/single-native.json"
python - "$out" <<'PY'
import sys
from pathlib import Path
from experiments.cale import single_data
single_data.gate(Path(sys.argv[1]))
PY
for d in single-{214,215}{a,b}; do
  for j in 0 1 2; do
    python -m experiments.cale.single_gpu "$out/$d" "$RUN/55-blend" "$SRC" "$j"
    python -m experiments.cale.companions_gpu "$out/$d" "$RUN/55-blend" "$SRC" "$j"
  done
done
cp experiments/cale/{single_view.html.in,single-bracket-plan.json} "$out/"
python - "$out" <<'PY'
import json
import sys
from pathlib import Path
from experiments.cale import (
    companions_report, single_figure, single_partition, single_repeats,
    single_report, single_bracket, spacing_failures, preflight,
)
root = Path(sys.argv[1])
jobs = [
    ("single-repeats", single_repeats),
    ("single-audit", single_report),
    ("single-partition", single_partition),
    ("single-bracket", single_bracket),
    ("companions-audit", companions_report),
]
if not any(v["pass"] for v in preflight.read(root / "spacing-native.json").values()):
    jobs.append(("spacing-failures", spacing_failures))
for key, module in jobs:
    with (root / (key + ".json")).open("x") as f:
        print(json.dumps(module.report(root), indent=2, allow_nan=False), file=f)
with (root / "single.html").open("x") as f:
    f.write(single_figure.build(root))
PY
```

The local pre-run manifest bound 817 source and native input files to the exact private worktree revision. The public lab includes the runnable subset and no private Git repository, host settings, model weights, activation tensors or model-generated transcripts. Compare the trial references, protocol digests, paired logits and component checks. Execution times are allowed to differ.

## Routing count replay

In `labs/circuit_library` keep study 216 (the same 214 and 215 BD lists) separate from the 192 new lists in 217 and 218. The preregistered numerical contrasts and per-cohort exactness rules are in `drift_plan.py` and `loads_plan.py` under `experiments/cale`. The check uses complete BF16 experts and measured scores. These files contain no model weights or raw hidden states.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.drift_report | cmp - experiments/cale/drift-audit.json
python -m experiments.cale.loads_report | cmp - experiments/cale/loads-audit.json
python -m experiments.cale.drift_figure | cmp - experiments/cale/drift.html
node tests/cale_drift_viewer.cjs
python -m pytest -q tests/test_cale_drift*.py tests/test_cale_loads*.py
```

For a GPU replay, use the [prior full-checkpoint setup](#matched-token-boundaries) and the same accelerator type, library versions and math settings. Use a new destination and a single visible device per process. The 55% directory supplies the nonexpert backbone. Each layer receives the complete original expert tensors from the pinned source, not the reduced experts. The four 216 folders need the original rules, predictions, plain controls and companion files. New 217 and 218 folders start empty. Do not rerun a completed shard in place.

```bash
set -eo pipefail
: "${ROOT:?fresh result parent}" "${PACK:?backbone}" "${MODEL_DIR:?full source}"
python -m experiments.cale.loads_plan "$PACK" | cmp - experiments/cale/loads-inputs.json
for name in single-214a single-214b single-215a single-215b; do
  mkdir "$ROOT/$name"
  cp experiments/cale/"$name"/{rules,predictions,plain-?,companions-?}.json "$ROOT/$name/"
  for j in 0 1 2; do
    python -m experiments.cale.drift_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "$j"
    cmp "$ROOT/$name/drift-$j.json" "experiments/cale/$name/drift-$j.json"
  done
done
for pair in loads-217a:280387 loads-217b:280389 loads-218a:280392 loads-218b:280393; do
  name=${pair%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.loads_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j"
    cmp "$ROOT/$name/loads-$j.json" "experiments/cale/$name/loads-$j.json"
  done
done
```

For each mode the three integer masks compare the target output after layers 0–39 with its own baseline, the other baseline and the opposite side of the same mode. Side a uses ordinary peer cuts in 216 and 217 or the same cue in 218. Side b changes those cuts or reverses the peer question and changes the peer options. A set bit means that some target value differed. The layer zero probe triples count differing elements and rows and give the peak absolute difference. The load triples instead count routes with altered expert load, changed rows with altered load and changed rows at constant load. Exact replay here is conditional on implementation and hardware. Preserve discrepancies on other systems as separate evidence.

## Single-recipient bracket tests

Use the [study note](experiments/cale/HINGE.md) with the [frozen design](experiments/cale/hinge_plan.py) and [item viewer](experiments/cale/hinge.html). The tests use 96 lists for 219 and another 96 for 220. Treat the two primary execution modes as repeated measurements of the same lists. The ordinary eight-row batch has only five interventions and is descriptive. Do not drop errors or ties.

From `labs/circuit_library`, the score checks require NumPy. Install the existing test dependencies including PyTorch for the synthetic tensor checks. No model is needed for these commands.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.cale.hinge_data | cmp - experiments/cale/hinge-native.json
python -m experiments.cale.hinge_report | cmp - experiments/cale/hinge-audit.json
python -m experiments.cale.hinge_figure | cmp - experiments/cale/hinge.html
node tests/cale_hinge_viewer.cjs
python -m pytest -q tests/test_cale_hinge*.py
```

To recompute the activations, start with the [same full text model and backend](#routing-count-replay) and one visible GPU per process. The packed directory supplies the backbone, and all 40 sets of full expert tensors come from the original checkpoint. Use a new result parent. Run all 12 baseline shards before any edit. The gate compares the original hashes across both cohorts. A different arithmetic backend may produce different logits. Preserve any such results separately and do not change the signature to force a match.

```bash
set -eo pipefail
: "${ROOT:?fresh result parent}" "${PACK:?backbone}" "${MODEL_DIR:?full source}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.cale.hinge_plan "$PACK" | cmp - experiments/cale/hinge-inputs.json
for phase in base edit; do
  for pair in hinge-219a:280394 hinge-219b:280396 hinge-220a:280397 hinge-220b:280405; do
    name=${pair%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.hinge_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
```

Each shard contains 16 lists in steps of three. Keys 0, 1, 2, 4 and 5 denote the original target, swapped labels, swapped irrelevant labels, second slot and its label swap. Each entry stores logits in A–D order. The `checks` fields count changed positions before the first changed label in two pairs at output 23, and before and after the first closing bracket comparing L with LU at output 24. Permutation diagnostics measure change length, relative error and cosines. The GPU run checks the restored tensors in memory. CPU replay independently checks the saved logits and summaries. No activation tensors are distributed.

## Fixed expert grid and cross-list transfer

Studies 221–223 share a [study note](experiments/cale/BANK.md) and [offline viewer](experiments/cale/bank.html). Study 221 reuses 24 lists from 219a. Each of 222 and 223 uses 96 previously unseen pairs of disjoint recipient and donor lists. The comparisons are specified in [bank_plan.py](experiments/cale/bank_plan.py) and [bank_transfer.py](experiments/cale/bank_transfer.py). From `labs/circuit_library` run the following CPU checks with the same dependencies as the single-recipient tests.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.bank_report | cmp - experiments/cale/bank-audit.json
python -m experiments.cale.bank_data | cmp - experiments/cale/bank-native.json
python -m experiments.cale.bank_audit | cmp - experiments/cale/bank-transfer.json
python -m experiments.cale.bank_figure | cmp - experiments/cale/bank.html
node tests/cale_bank_viewer.cjs
python -m pytest -q tests/test_cale_bank*.py
```

For an exact GPU replay, use the [same source and execution environment](#single-recipient-bracket-tests), one visible device per process and an empty results parent. The backbone comes from the packed directory. All 256 expert tensors in each layer come from the full source. Compare the native evidence before editing. Preserve a mismatch as a separate run on a different backend.

```bash
set -eo pipefail
: "${ROOT:?fresh result parent}" "${PACK:?backbone}" "${MODEL_DIR:?full source}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROOT/bank-221"
for j in 0 1 2; do
  python -m experiments.cale.bank_probe "$ROOT/bank-221" "$PACK" "$MODEL_DIR" "$j"
  cmp "$ROOT/bank-221/probe-$j.json" "experiments/cale/bank-221/probe-$j.json"
done
python -m experiments.cale.bank_transfer "$PACK" | cmp - experiments/cale/bank-inputs.json
for phase in base edit; do
  for pair in bank-222a:280407 bank-222b:280408 bank-223a:280409 bank-223b:280411; do
    name=${pair%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.bank_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
```

In 221, `first` records differences at the first divergent layer as changed components, changed rows and maximum absolute difference. In the grouped baselines for 222 and 223, each five-by-five table of bitmasks compares the two originals, forward swap and restoration, then reverse swap and restoration. Columns are prefix inputs to experts, top-k identities, routing weights, expert outputs and layer outputs. A set bit means a mismatch at that layer. Probe 53 is the last position before either label, whereas position 93 reads the final answer. The separate grid prefix masks track all seven input pairs through the 40 layers. The 23/24 edits save measurements only, and `d.` identifies branches from the cross-list additive edit. No raw hidden tensors or model files are included.

## Frozen first-letter vectors

[Studies 224–226](experiments/cale/ATLAS.md) • [interactive geometry and individual failures](experiments/cale/atlas.html) • [prespecified comparisons](experiments/cale/atlas_plan.py). The 96 calibration examples come entirely from study 222. The two 96-list cohorts each contain a 48-list subset for testing three held-out directions. The separate recipient-only replay checks implementation dependence, using the same examples. The extra bracket-only measurement is exploratory.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.atlas_data | cmp - experiments/cale/atlas-native.json
python -m experiments.cale.atlas_report | cmp - experiments/cale/atlas-report.json
python -m experiments.cale.atlas_check | cmp - experiments/cale/atlas-replay.json
python -m experiments.cale.atlas_figure | cmp - experiments/cale/atlas.html
node tests/cale_atlas_viewer.cjs
python -m pytest -q tests/test_cale_atlas*.py
```

Use the [fixed expert grid environment](#fixed-expert-grid-and-cross-list-transfer) and a fresh output directory. For exact replay use identical hardware, software and numeric precision. Make one GPU visible per process. Preserve any divergent run separately. Keep the six derived tensors in the private output directory. The archive contains digests, scalar diagnostics and four-choice scores.

```bash
set -eo pipefail
: "${ROOT:?fresh result parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROOT/atlas-224"
for j in 0 1 2; do
  python -m experiments.cale.atlas_calib "$ROOT/atlas-224" "$PACK" "$MODEL_DIR" "$j"
  cmp "$ROOT/atlas-224/calib-$j.json" "experiments/cale/atlas-224/calib-$j.json"
done
python -m experiments.cale.atlas_plan "$PACK" "$ROOT/atlas-224" | cmp - experiments/cale/atlas-inputs.json
for phase in base edit replay; do
  for pair in atlas-225a:280421 atlas-225b:280422 atlas-226a:280424 atlas-226b:280427; do
    name=${pair%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      if test "$phase" = replay; then
        python -m experiments.cale.atlas_replay "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j"
      else
        python -m experiments.cale.atlas_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j" "$phase"
      fi
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
```

Rows 0 and 1 are the recipient and its label swap. The primary study runs donor rows 12 and 13 for the per-question benchmark only. In the replay, only rows 0 and 1 are constructed. The two label states still come from row 1. `direct.add` uses a frozen mean, `star.add` uses two differences from A and `paired` is the per-question benchmark. Each prefix bit records a mismatch at a layer. Check both restoration directions and the same-start, wrong-end control before interpreting any success rate.

## Five factors and later attention

[Studies 227–230](experiments/cale/LIMB.md) · [offline explorer](experiments/cale/limb.html) · [fixed comparisons](experiments/cale/limb_plan.py) · [crossing schedules](experiments/cale/limb_trace.py). Only 228 and 229 are fresh cohorts. Study 227 checks reconstruction on old lists. Study 230 reuses the first 24 lists from each cohort to explore transport across layers.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.limb_audit | cmp - experiments/cale/limb-audit.json
python -m experiments.cale.limb_data | cmp - experiments/cale/limb-native.json
python -m experiments.cale.limb_report | cmp - experiments/cale/limb-report.json
python -m experiments.cale.limb_trace | cmp - experiments/cale/limb-trace.json
python -m experiments.cale.limb_figure | cmp - experiments/cale/limb.html
node tests/cale_limb_viewer.cjs
python -m pytest -q tests/test_cale_limb*.py
```

For model replay, use the [fixed expert grid](#fixed-expert-grid-and-cross-list-transfer) with the same versions, hardware and precision. Make one GPU visible per process. Start in a fresh output parent and complete the [224 calibration](#frozen-first-letter-vectors) there first. Leave the private tensors under `$ROOT/atlas-224`. The probe compares against archived 225a. Both main cohorts must pass native file checks before any edit. If checks fail, retain the run separately.

```bash
set -eo pipefail
: "${ROOT:?output parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROOT/limb-227"
for j in 0 1 2; do
  python -m experiments.cale.limb_probe "$ROOT/limb-227" "$PACK" "$MODEL_DIR" "$j"
  cmp "$ROOT/limb-227/probe-$j.json" "experiments/cale/limb-227/probe-$j.json"
done
python -m experiments.cale.limb_plan "$PACK" | cmp - experiments/cale/limb-inputs.json
for phase in base edit; do
  for pair in limb-228a:280439 limb-228b:280440 limb-229a:280442 limb-229b:280444; do
    name=${pair%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.limb_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
for pair in limb-230a:280439 limb-230b:280442; do
  name=${pair%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.limb_sweep "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j"
    cmp "$ROOT/$name/trace-$j.json" "experiments/cale/$name/trace-$j.json"
  done
done
```

A mask selects realized operands at position 55 in decoder block 24, indexed from zero. Bits 1, 2, 4, 8 and 16 denote the incoming residual, attention output, attention injection coefficient, expert output and expert injection coefficient. The other positions use L for u and L+Δ for t. The late swaps recompute the expert block. The sweep compares allowing U to influence the suffix through layer i, strictly after i, only at i or everywhere except i. It still permits downstream computation on information already transmitted. See the per-list four-way scores for ties and individual failures.

## Joint crossings and attention projections

[Studies 231–235](experiments/cale/DUET.md) · [offline selector](experiments/cale/duet.html) · [fixed hypotheses](experiments/cale/duet_plan.py) · [exploratory projection design](experiments/cale/duet_read.py). Study 231 replays the 48 examples of 230. The next two studies use two fresh 96-list cohorts. Study 234 uses the first 24 examples from each of these. Study 235 reuses all 192 after observing both joint closure results, searching for other crossings one layer at a time. The second-slot prompts and repeated projection measurements do not increase the number of independent lists.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.duet_route | cmp - experiments/cale/duet-probe.json
python -m experiments.cale.duet_data | cmp - experiments/cale/duet-native.json
python -m experiments.cale.duet_report | cmp - experiments/cale/duet-report.json
python -m experiments.cale.duet_read | cmp - experiments/cale/duet-read.json
python -m experiments.cale.duet_extra | cmp - experiments/cale/duet-extra.json
python -m experiments.cale.duet_figure | cmp - experiments/cale/duet.html
node tests/cale_duet_viewer.cjs
python -m pytest -q tests/test_cale_duet*.py
```

Use the [previous environment](#five-factors-and-later-attention) and a fresh output parent with [the six locally regenerated vectors](#frozen-first-letter-vectors) under `$ROOT/atlas-224`. Make one GPU visible per process. The probe accepts the exact archived 230 shards copied below, or use a separately reproduced 230 run with matching digests. Keep any diverging result in its own directory. All model calculations use the single-input fixed expert grid.

```bash
set -eo pipefail
: "${ROOT:?fresh parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for panel in limb-230a limb-230b; do
  mkdir "$ROOT/$panel"
  cp experiments/cale/"$panel"/trace-*.json "$ROOT/$panel/"
done
for pair in duet-231a:280439 duet-231b:280442; do
  name=${pair%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.duet_probe "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j"
    cmp "$ROOT/$name/probe-$j.json" "experiments/cale/$name/probe-$j.json"
  done
done
python -m experiments.cale.duet_plan "$PACK" | cmp - experiments/cale/duet-inputs.json
for phase in base edit; do
  for pair in duet-232a:280446 duet-232b:280449 duet-233a:280450 duet-233b:280455; do
    name=${pair%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.duet_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
for pair in duet-234a:280446 duet-234b:280450; do
  name=${pair%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.duet_head "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j"
    cmp "$ROOT/$name/head-$j.json" "experiments/cale/$name/head-$j.json"
  done
done
for pair in duet-235a:280446 duet-235b:280449 duet-235c:280450 duet-235d:280455; do
  name=${pair%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.duet_extra_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${pair##*:}" "$j"
    cmp "$ROOT/$name/extra-$j.json" "experiments/cale/$name/extra-$j.json"
  done
done
```

Intervene immediately before each of layers 25–39 at position 55. Each node represents one unique partial schedule. The rest of the sequence continues from that node's parent. Compare the 27 and 31 factorial on both backgrounds. A cut at 27 leaves 31 available, and vice versa. For the projection analysis, in each two-character code the first symbol denotes 27, the second 31. Zero leaves the receiver unchanged, k replaces only keys, v only values, and b both. Check K+V against live state transfers at every downstream position. Destination tests restrict the input to the attention output projection under the same prefix and suffix. All layer numbers start at zero.

## Three layers and projected values

[Studies 236–240](experiments/cale/TRIO.md) · [offline viewer](experiments/cale/trio.html) · [frozen tests](experiments/cale/trio_plan.py) · [inference](experiments/cale/trio_stats.py). Study 236 recomputes 57 combinations on each of the 48 lists shared by 234 and 235. Studies 237 and 238 use separate 96-list cohorts. The second slot changes option placement on the same lists. The joint specificity gate failed, so study 239 has unit tests and a design only. Study 240 repeats all 192 first-slot cases, prompted by the missed first-cohort controls.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.trio_replay | cmp - experiments/cale/trio-probe.json
python -m experiments.cale.trio_data | cmp - experiments/cale/trio-native.json
python -m experiments.cale.trio_report | cmp - experiments/cale/trio-report.json
python -m experiments.cale.trio_context | cmp - experiments/cale/trio-context.json
python -m experiments.cale.trio_figure | cmp - experiments/cale/trio.html
node tests/test_cale_trio_viewer.cjs
python -m pytest -q tests/test_cale_trio*.py
```

Use the [same environment and single-input expert grid](#joint-crossings-and-attention-projections) and a fresh output parent with the [six frozen vectors](#frozen-first-letter-vectors) under `$ROOT/atlas-224`. Make one GPU visible per process. Start from the verified historical 234 and 235 scores in the archive or the same files regenerated by the preceding protocol. Keep divergent files separately. Compare the native runs against the pinned originals before editing.

```bash
set -eo pipefail
: "${ROOT:?fresh parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ref in duet-234a duet-234b duet-235a duet-235c; do
  mkdir "$ROOT/$ref"
  cp experiments/cale/"$ref"/*.json "$ROOT/$ref/"
done
for panel in trio-236a:280446 trio-236b:280450; do
  name=${panel%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.trio_probe "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j"
    cmp "$ROOT/$name/probe-$j.json" "experiments/cale/$name/probe-$j.json"
  done
done
python -m experiments.cale.trio_plan "$PACK" | cmp - experiments/cale/trio-inputs.json
for phase in base edit; do
  for panel in trio-237a:280457 trio-237b:280458 trio-238a:280460 trio-238b:280462; do
    name=${panel%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.trio_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
for panel in trio-240a:280457 trio-240b:280458 trio-240c:280460 trio-240d:280462; do
  name=${panel%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.trio_context_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j"
    cmp "$ROOT/$name/context-$j.json" "experiments/cale/$name/context-$j.json"
  done
done
```

The 15-bit source path covers layers 25–39. A zero in a projection code keeps the receiver. Projection symbols refer to the indexed layers 27, 31, 35, 39 in order. Restore position 55 after every projection intervention. The source-control and projection contrasts use separate direction and norm checks. For discrete contrasts the reported lower quantile comes from the empirical stratified distribution by integer convolution. For margins require both independent Monte Carlo estimates and all four stratum means to exceed the threshold. Preserve all failed tests.

Study 240 fixes the absolute exposure at 27 and 31. Other exposures start low for pass and high for cut. Compute high minus low for each probe site on both backgrounds. Average the four contrasts inside each list before comparing sites. In the 35-only projection grid, the first two symbols specify the earlier imports and the last symbol specifies the K/V edit at 35. The earlier study remains the primary comparison.

## Conditional routes and the contribution of keys

[Studies 241–245](experiments/cale/KEYPATH.md) · [offline viewer](experiments/cale/keypath.html) · [fixed comparisons](experiments/cale/keypath_plan.py) · [inference](experiments/cale/keypath_stats.py). Study 241 reruns all 192 lists in 240 using new projections for each suffix. The next two studies contain 96 new lists each. Preserve the original 237/238 control failures. The four earlier states are paired within a list. They do not supply four independent observations.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.keypath_replay | cmp - experiments/cale/keypath-probe.json
python -m experiments.cale.keypath_data | cmp - experiments/cale/keypath-native.json
python -m experiments.cale.keypath_report | cmp - experiments/cale/keypath-report.json
python -m experiments.cale.readmap | cmp - experiments/cale/readmap-report.json
python -m experiments.cale.keypath_figure | cmp - experiments/cale/keypath.html
node tests/test_cale_keypath_viewer.cjs
python -m pytest -q tests/test_cale_keypath*.py tests/test_cale_readmap*.py
```

Use the [same environment and single-input expert grid](#three-layers-and-projected-values) and a fresh output parent with the [six frozen vectors](#frozen-first-letter-vectors) under `$ROOT/atlas-224`. Make one GPU visible per process. Start from the verified historical 237, 238 and 240 scores in the archive or the same files regenerated by the preceding protocol. Keep divergent files separately. Compare the native runs against the pinned originals before editing.

```bash
set -eo pipefail
: "${ROOT:?fresh parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ref in trio-237a trio-237b trio-238a trio-238b trio-240a trio-240b trio-240c trio-240d; do
  mkdir "$ROOT/$ref"
  cp experiments/cale/"$ref"/*.json "$ROOT/$ref/"
done
for panel in keypath-241a:280457 keypath-241b:280458 keypath-241c:280460 keypath-241d:280462; do
  name=${panel%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.keypath_probe "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j"
    cmp "$ROOT/$name/probe-$j.json" "experiments/cale/$name/probe-$j.json"
  done
done
python -m experiments.cale.keypath_plan "$PACK" | cmp - experiments/cale/keypath-inputs.json
for phase in base edit; do
  for panel in keypath-242a:280463 keypath-242b:280464 keypath-243a:280468 keypath-243b:280469; do
    name=${panel%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.keypath_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
done
```

The edit grid keeps the true donor value while testing all eight subsets of keys at layers 27, 31 and 35. Letters v and b import a value alone or both signals. A and C rotate the key displacement and W follows a length-matched wrong endpoint. Compare the change on adding each key last against each alternative, then compute its average over six orders as a separate hypothesis. A site contrast always measures the new letter under high minus low. The projection contrasts use the new letter on transfer and the original letter on restoration. Analyze both directions separately. Logit gaps use the strongest competing letter. The local norm summaries pool all positions after the source and do not identify any individual heads or weights.

**Historical weight pilot.** Study 244 fits the three directions only on the older 237 lists. Keep the private calibration shards in the experiment parent. Proceed to 245 on the older 238 lists after checking each calibration hash. All model copies and XOR restoration patches remain transient. Both the unchanged and the restored branches must recover each archived original score. Cross-device math may affect these strict checks. Preserve any disagreements separately.

```bash
set -eo pipefail
: "${ROOT:?same parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for panel in readmap-244a:280457 readmap-244b:280458 readmap-245a:280460 readmap-245b:280462; do
  name=${panel%:*}
  mkdir "$ROOT/$name"
  for j in 0 1 2; do
    python -m experiments.cale.readmap_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j"
    cmp "$ROOT/$name/map-$j.json" "experiments/cale/$name/map-$j.json"
  done
done
```

Use the pre-edit difference at the first closing bracket on the value projection input. Fit the rank-three letter basis P using all six paired means. Remove (WP)Pᵀ at all positions or subtract (WP)Qᵀ for either seeded complement Q. Compare the transfer preference swing and natural prompt sensitivities separately. The trial uses historical cases and is exploratory.

## Causal tests of value weights and positions

[Studies 246–247](experiments/cale/LOCUS.md) · [offline viewer](experiments/cale/locus.html) · [fixed plan](experiments/cale/locus_plan.py) · [interventions](experiments/cale/locus_ops.py) · [paired tests](experiments/cale/locus_stats.py).

Recompute the native gate and the independent contrasts on CPU. Each of the 192 lists has four unmodified prompts plus L and R, two internal conditions. Count one paired observation per list. Use the same software environment as in the preceding section.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cale.locus_data | cmp - experiments/cale/locus-native.json
python -m experiments.cale.locus_report | cmp - experiments/cale/locus-report.json
python -m experiments.cale.locus_followup | cmp - experiments/cale/locus-followup.json
python -m experiments.cale.locus_redirect | cmp - experiments/cale/locus-redirect.json
python -m experiments.cale.locus_figure | cmp - experiments/cale/locus.html
node tests/test_cale_locus_viewer.cjs
python -m pytest -q tests/test_cale_locus*.py
```

For fresh forward passes, reproduce [the historical calibration](#conditional-routes-and-the-contribution-of-keys) through study 245. Use the resulting private experiment parent with atlas-224, trio-237a/b and readmap-244a/b, including the regenerated private calibration shards. The reviewed code checks all fit, basis, source matrix and patch hashes against the committed pilot. There is no refit on the test lists. Use one visible GPU per process, the frozen backbone and the same expert grid. Keep any divergent scores separate. Complete all native shards and check both gates before intervening.

```bash
set -eo pipefail
: "${ROOT:?experiment parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.cale.locus_plan "$PACK" | cmp - experiments/cale/locus-inputs.json
for phase in base edit; do
  for panel in locus-246a:280472 locus-246b:280473 locus-247a:280474 locus-247b:280476; do
    name=${panel%:*}
    if test "$phase" = base; then mkdir "$ROOT/$name"; fi
    for j in 0 1 2; do
      python -m experiments.cale.locus_gpu "$ROOT/$name" "$PACK" "$MODEL_DIR" "${panel##*:}" "$j" "$phase"
      cmp "$ROOT/$name/$phase-$j.json" "experiments/cale/$name/$phase-$j.json"
    done
  done
  if test "$phase" = base; then
    python -c 'import json,sys; from pathlib import Path; from experiments.cale.locus_data import main; print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))' "$ROOT" | cmp - experiments/cale/locus-native.json
  fi
done
python -c 'import json,sys; from pathlib import Path; from experiments.cale.locus_report import main; print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))' "$ROOT" | cmp - experiments/cale/locus-report.json
```

The physical trials replace all rows of the value-projection map at layers 27, 31 and 35. The positional trials mix the original and edited projection outputs on identical incoming states at one token or its complement. The key experiment uses original weights. At layer 31, apply a main effect, an interaction or their sum before the output projection over all 38 later positions. Verify reconstruction against direct K+V transfer and cancel back to V alone. Each component also has two length-matched rotation controls. The statistics use a fixed family of 256 with 104 contrasts per cohort and 16 native gate tests. [Study 248](experiments/cale/locus_followup.py) uses the remaining 16 contrasts per cohort. It was designed after viewing the first 48 lists in 246. Study 247 was held out from this decision. It is the only validation set for the additional hypotheses. The follow-up uses no extra model evaluations.

**Study 249 · arithmetic only.** Read three verified source tensors and the original private study 237 contrast shards. On CPU, fit the same centered prototypes and check every letter permutation, both matched controls, ordered composition, inverse edits, and bitwise undo. Compare with the public [scalar results and fingerprints](experiments/cale/locus-permutation.json). The following command uses no GPU, no new prompts and no forward passes. It tests numerical implementation on the calibration data. Study 250 separately evaluates behavior on reused examples.

```bash
set -eo pipefail
: "${ROOT:?experiment parent}" "${MODEL_DIR:?source}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -m experiments.cale.locus_permute "$ROOT" "$MODEL_DIR" | cmp - experiments/cale/locus-permutation.json
```

**Study 250 · exploratory forward passes.** Keep the same parent, historical trio-238a scores and the regenerated study 237 calibration. Use the first 48 lists of 238. Apply BADC, CDAB and DCBA separately on physical copies. Do not pool these samples with either fresh cohort. Score each prompt against its assigned letter, the other two assignments and the original target. Preserve controls and failures.

```bash
set -eo pipefail
: "${ROOT:?experiment parent}" "${PACK:?backbone}" "${MODEL_DIR:?source}"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROOT/locus-250a"
for j in 0 1 2; do
  python -m experiments.cale.locus_redirect_gpu "$ROOT/locus-250a" "$PACK" "$MODEL_DIR" 280460 "$j"
  cmp "$ROOT/locus-250a/redirect-$j.json" "experiments/cale/locus-250a/redirect-$j.json"
done
python -c 'import json,sys; from pathlib import Path; from experiments.cale.locus_redirect import main; print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))' "$ROOT" | cmp - experiments/cale/locus-redirect.json
```
