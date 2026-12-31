"""A pinned experimental intervention, never a model or an automatic prompt policy.

Only the archived second-context sequence-first mean is supported. The caller
decides when the experiment applies. No recipient's paired state is accepted.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np

SHA = "3d7ea0bc200a2ea7ac962391a3300cfb700149d142c28a6564a6d05eb02cbccd"
NAME = "role-34-59-60.f64"
SITES = (59, 60)


def decode(raw):
    if len(raw) != 2 * 8192 * 8 or sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected 745 direction")
    return np.frombuffer(raw, dtype="<f8").reshape(2, 8192)


def export(root):
    """Require all independent copies to agree before extracting the second mean."""
    source = root / "pivot-745"
    previous = None
    for j in range(3):
        pair = np.load(source / f"directions-{j}.npy", allow_pickle=False)
        if (
            pair.shape != (2, 2, 8192)
            or pair.dtype != np.float64
            or not np.isfinite(pair).all()
        ):
            raise ValueError("invalid mean bank")
        data = pair.astype("<f8").tobytes()
        if previous is not None and data != previous:
            raise ValueError("different mean banks")
        previous = data
    raw = previous[2 * 8192 * 8 :]
    decode(raw)
    path = source / NAME
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("existing intervention differs")
    else:
        with path.open("xb") as f:
            f.write(raw)
    return path


class Intervention:
    def __init__(self, path):
        self._raw = Path(path).read_bytes()
        decode(self._raw)

    def apply(self, x, *, layer, direction):
        """Apply once to a BF16 residual at the input of layer 34, positions 59 and 60."""
        import torch

        if layer != 34 or direction not in ("toCapital", "toUppercase"):
            raise ValueError("unsupported layer or direction")
        if (
            x.ndim != 3
            or x.shape[1:] != (64, 8192)
            or x.dtype != torch.bfloat16
            or x.requires_grad
        ):
            raise ValueError("expected inference-time 64-token Qwen4 residuals")
        d = torch.from_numpy(decode(self._raw).copy()).to(x.device)
        z = x.clone()
        z[:, SITES] = (
            x[:, SITES].double() + (d if direction == "toCapital" else -d)
        ).to(x.dtype)
        return z


if __name__ == "__main__":
    path = export(Path(__file__).resolve().parent)
    print(path.name, path.stat().st_size, SHA)
