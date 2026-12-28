# Physical pruning of the 55% blend

[Study four](RESULTS.md) · [Packed run data](evidence/physical-audit.json) · [한국어](README.ko.md)

Can the retained channels be stored without the remaining weights and still produce the same answers? We exported the 55% blend from study four and cold-loaded the new directory with no access to the source checkpoint through the loader. The original BF16 files were left intact. This is an experimental text inference path.

## What changed on disk

| Tensor payload | Original GiB | Packed GiB |
|---|---:|---:|
| Routed expert matrices, including new indices | 60.00 | 27.01 |
| N-gram lookup | 38.15 | 38.15 |
| Other tensors, including unused visual and MTP entries | 7.69 | 7.69 |
| **Total** | **105.84** | **72.85** |

The export kept 2,359,296 of 5,242,880 internal channels. For each channel, it stored the two 2,048-element BF16 rows, the matching output column, and a 32-bit channel index. Each saved projection was compared bitwise with its source. The table was reassembled in numeric shard order. The total tensor payload fell by **31.17%**. The folder, including tokenizer and headers, occupied 78,246,581,197 bytes. Export and checks took 655 seconds in this run.

## End-to-end evaluation

Both packed readers ran sequentially on the same three L40S devices with the table mapped on the CPU. They used identical prompts, 20 examples per batch, greedy decoding, a 512-token limit and no retraining. Times cover two free-response batches and exclude model loading and forced-choice scoring.

| Reader | Arithmetic /20 | Capitals /20 | Strict /40 | Generated tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Dense masked, earlier run | 20 | 20 | 32 | 10,008 | 112.48 |
| Packed, exact | 20 | 20 | 32 | 10,008 | 149.49 |
| Packed, direct | 20 | 20 | 32 | 10,096 | 84.85 |

- **Exact** reproduced all 40 final response records and 80 choice score vectors. The SHA-256 digests for all three answer files match the [previous run](evidence/cross-audit.json).
- **Direct** preserved every content verdict and the strict total. Two arithmetic answers gained strict credit and two lost it. Only 8/40 final texts and 3/40 complete records matched. The 80 choice score vectors matched because those prompts use the same prefill path.
- **Timing** fell by 43.24% for direct versus exact in this one sequential run. Exact ran first. Warm caches, generated lengths and device sharing affect timing. The earlier masked run used four GPUs and different table placement. Those differences limit comparisons with the earlier run. No single-request latency or general speedup is established.

Peak PyTorch allocation reached 12.54 GiB on the busiest card. Peak reservation reached 12.65 GiB. These are cumulative peaks for the process. Moving the lookup to the host also affects GPU memory. The initial full-layer temporary allocation failed during generation under the memory cap. Splitting prefill at an expert boundary and sharing a fixed buffer resolved it.

## Projection checks

With identical synthetic hidden states, routes and real weights at layers 0, 19 and 39, the exact path matched masked output at batch sizes 1, 20 and 64. At batch 20 the three median dense times ranged from 4.13 to 4.17 ms. Direct times ranged from 0.27 to 0.94 ms. For batches 1 and 20 the maximum relative L2 difference of the direct outputs was below 0.001. These are individual layer measurements. The [benchmark](experiments/cale/packed_bench.py) records 12 CUDA-event samples of five calls after warmup.

## Rebuild the packed checkpoint

Follow the [snapshot verification steps](REPRODUCE.md#gpu-environment) first. Set the working directory to `labs/circuit_library`. The exporter requires the published mask ZIP, a verified local BF16 snapshot and at least 114 GB free. It refuses to reuse an existing destination. The published mask encodes channel identities, so a different model revision or a fresh mask archive is not interchangeable.

```sh
REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
SRC="models/Qwen4-35B-A3B/$REV"
MASK=evidence/qwen4-cross-masks.zip
RUN=results/physical-5
mkdir -p "$RUN"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m experiments.cale.pack_model "$RUN/55-blend" --source "$SRC" --library "$MASK"
python -m experiments.cale.pack_model "$RUN/55-blend" --verify
```

The exporter stores shared weights, a contiguous n-gram table, 40 files of BF16 projections, channel indices, the compatible tokenizer, configuration and original license. Read [the loader](experiments/cale/packed_runtime.py) before using it. This layout requires a custom reader and the tested Transformers internals. The reader is text-only. It keeps the large lookup on the host and uses a single inference stream with shared workspace on each GPU. The archive does not require the parent checkpoint during inference.

## Evaluate

The isolated projection benchmark reads three original layers to compare against dense masking. Run it separately from the end-to-end evaluation. The evaluation uses the exported directory only, with the original English prompts in code. Both readers use grouped prefill in two expert groups. For up to 32 input rows, the exact reader restores the channel positions for native BF16 batch matrix multiplication. The direct reader uses Triton to multiply only retained columns and rows. Its reduction order differs. The 640 MiB workspace covers the measured decode batch of 20 and the split prefill path.

```sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0 python -m experiments.cale.packed_bench "$SRC" "$RUN/55-blend" "$MASK" "$RUN/bench.json"
CUDA_VISIBLE_DEVICES=0,1,2 python -m experiments.cale.packed_eval "$RUN/55-blend" "$RUN"
```

The evaluation requires three GPUs, each with at least 13.6 GiB free at startup, and adequate system RAM for the 38.15 GiB mapped table. The measured environment used L40S GPUs. Do not infer a consumer GPU fit from the payload reduction.

To compare with **your own** [study four](REPRODUCE.md#cross-domain-test), use the raw study-four directory including `audit.json`. The audit checks that the prompts and 55% blend mask are identical before pairing. A different mask from a regenerated run cannot establish equivalence to the published blend.

```sh
python -m experiments.cale.packed_audit "$RUN" results/cross-domain-4 > "$RUN/audit.json"
```

The public evidence contains aggregate scores, checksums and timings. It excludes the original weights, packed checkpoint, individual completions and deployment details.
