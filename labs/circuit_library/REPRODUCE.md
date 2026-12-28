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
