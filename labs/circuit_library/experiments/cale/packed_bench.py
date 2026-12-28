"""Compare the same expert inputs under dense masking and two packed readers."""

import argparse
import statistics
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.cale import (
    circuit_library,
    full,
    pack_model,
    packed_runtime,
    preflight,
    routed,
)


def timing(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(24)]
    for start, end in zip(events[::2], events[1::2], strict=True):
        start.record()
        for _ in range(5):
            fn()
        end.record()
    torch.cuda.synchronize()
    series = [
        start.elapsed_time(end) / 5
        for start, end in zip(events[::2], events[1::2], strict=True)
    ]
    return {"median_ms": statistics.median(series), "trials_ms": series}


def compare(source, folder, mapping, layer, mask):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    config = Qwen4MoeTextConfig(
        hidden_size=2048,
        moe_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
    )
    config._experts_implementation = "eager"
    with torch.device("meta"):
        dense = Qwen4MoeTextExperts(config)
    for name in ("gate_up_proj", "down_proj"):
        w = pack_model.tensor(source, mapping, preflight.expert_key(layer, name))
        setattr(dense, name, torch.nn.Parameter(w.cuda(), requires_grad=False))
    dense.eval()
    data = load_file(folder / f"experts-{layer:02d}.safetensors")
    pack_model.check_packed(data, mask)
    small = packed_runtime.PackedExperts(data, mask.shape).cuda().eval()
    small.scratch = small.gate.new_empty(160 * 1024 * 2048)
    stats = []
    with routed.native([dense], keep=mask[None]):
        for rows in (1, 20, 64):
            hidden = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda")
            ids = torch.rand(rows, 256, device="cuda").topk(8).indices
            weights = torch.randn(rows, 8, device="cuda").softmax(-1)
            inputs = (hidden, ids, weights)
            ref = dense(*inputs)
            obs = {"layer": layer, "batch": rows, "kept": int(mask.sum())}
            small.fast = False
            actual = small(*inputs)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            obs["exact_equal"] = True
            if rows <= 32:
                obs["dense"] = timing(partial(dense, *inputs))
                obs["exact"] = timing(partial(small, *inputs))
                small.fast = True
                y = small(*inputs)
                obs["direct"] = timing(partial(small, *inputs))
                error = (y.float() - ref.float()).norm() / ref.float().norm().clamp_min(
                    1e-10
                )
                if not torch.isfinite(error) or error.item() > 0.02:
                    raise ValueError(f"kernel drift {error}")
                obs["relative_error"] = float(error)
                print(
                    layer,
                    rows,
                    *(
                        round(obs[k]["median_ms"], 4)
                        for k in ("dense", "exact", "direct")
                    ),
                    float(error),
                    flush=True,
                )
            stats.append(obs)
    return stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 9 * 2**30:
        raise RuntimeError("need one GPU with headroom")
    torch.cuda.set_per_process_memory_fraction(0.17)
    torch.manual_seed(412)
    if pack_model.digest(args.library) != pack_model.LIB_SHA:
        raise ValueError("unrecognized library")
    mask = circuit_library.Library(args.library).load("55-blend")
    index = preflight.check_index(
        preflight.read(args.source / "model.safetensors.index.json")
    )
    reports = []
    for layer in (0, 19, 39):
        reports.extend(compare(args.source, args.folder, index, layer, mask[layer]))
    full.dump(args.out, reports)
    print("PASS", len(reports), "matched outputs")


if __name__ == "__main__":
    main()
