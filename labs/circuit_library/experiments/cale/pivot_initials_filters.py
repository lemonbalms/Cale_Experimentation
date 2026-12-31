"""Is the two-position lag structurally open before the gated delta scan?"""

import hashlib
import sys
from pathlib import Path

import torch
from torch.nn.functional import conv1d

from experiments.cale import pack_model, preflight
from experiments.cale.causal_stats import check


def response(w, position):
    # Match the left causal padding and discard outputs beyond the current sequence.
    check(w.ndim == 3 and w.shape[1:] == (1, 4) and 0 <= position < 64, "kernel")
    x = w.new_zeros(1, len(w), 64)
    x[0, :, position] = 1
    return conv1d(x, w, padding=3, groups=len(w))[0, :, 63]


def check_weights(w):
    check(
        w.shape == (8192, 1, 4)
        and w.dtype == torch.bfloat16
        and torch.isfinite(w).all(),
        "shape",
    )
    # Float32 conversion is exact for the BF16 coefficients. Measure the linear filter only.
    a = w.float()
    check(not response(a, 59).any(), "four-step negative control")
    for lag in range(4):
        check(response(a, 63 - lag).equal(a[:, 0, 3 - lag]), "lag orientation")
    row = response(a, 61)
    return [int((part != 0).sum()) for part in row.split([2048, 2048, 4096])]


def audit(source, packed):
    folder = Path(source)
    mapping = preflight.check_index(
        preflight.read(folder / "model.safetensors.index.json")
    )
    obj = preflight.read(Path(packed) / "config.json")
    cfg = obj.get("text_config", obj)
    keys = [
        "linear_conv_kernel_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
    ]
    check([cfg[k] for k in keys] == [4, 16, 32, 128, 128], "input layout")
    for layer in (34, 36, 38):
        check(cfg["layer_types"][layer] == "linear_attention", "layer kind")
        k = preflight.PREFIX + f"{layer}.linear_attn.conv1d.weight"
        w = pack_model.tensor(folder, mapping, k)
        digest = hashlib.sha256(
            w.contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        print(layer, check_weights(w), digest)


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit(*sys.argv[1:])
