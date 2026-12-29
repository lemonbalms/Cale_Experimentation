# Reproduce the circuit study

Use the [CPU quick start](README.md) to verify the published artifacts. This checks file hashes, question IDs, the per-item totals, paired comparisons, overlap statistics and retained bits. It cannot independently grade raw generations or recover activation traces from the published scores. The fork excludes model weights, transcripts and the original machine's service orchestration. Historical plan hashes identify the runs that produced the evidence. The public copy has a different source fingerprint after removing host references.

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
```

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

## Git provenance

The [public input manifest](evidence/match-inputs.json) covers 382 Python modules and 20 files across four native panels at commit `433456d`. To verify those exact files, run the first command at `c31a2e0`. The [secondary analysis](experiments/cale/match-factor-plan.json) adds one source module. Verify the [403-file manifest](evidence/match-factor-inputs.json) with the second command in the checkout containing the additional module. The manifest rejects any extra Python source in this directory.

```sh
# At c31a2e0
python -m experiments.cale.git_run verify evidence/match-inputs.json
# With the secondary analysis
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
