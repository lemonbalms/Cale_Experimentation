"""A read-only two-row response model. Deployment needs only the host expert input."""

import hashlib

import torch
from safetensors.torch import load_file, save_file


def extract(path, weights, bank, q):
    """Compile nominal shifts into four numbers. Never inspect a measured response."""
    if path.exists():
        raise FileExistsError(path)
    rows = weights[2:4].to(torch.bfloat16).cpu().contiguous()
    if not rows.double().equal(weights[2:4].cpu()):
        raise ValueError("inexact weight conversion")
    shift = (bank.cpu().double() @ q.cpu().double()) @ rows.double().T
    save_file({"rows": rows, "shift": shift}, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("changed reader")
    data = load_file(str(path))
    w, z = data["rows"], data["shift"]
    if (
        set(data) != {"rows", "shift"}
        or w.shape != (2, 2048)
        or w.dtype != torch.bfloat16
        or z.dtype != torch.float64
        or z.shape != (2, 2)
        or not torch.isfinite(z).all()
        or not torch.isfinite(w).all()
    ):
        raise ValueError("invalid reader")
    return w, z


def predict(x, rows, shift):
    """Return the nominal D minus B product and the two single-factor ablations."""
    g, u = (x.double() @ rows.double().T).unbind(1)
    (d, e), (b, c) = shift
    act = torch.nn.functional.silu
    return torch.stack(
        [
            act(g + d) * (u + e) - act(g + b) * (u + c),
            (act(g + d) - act(g + b)) * u,
            act(g) * (e - c),
        ],
        1,
    )
