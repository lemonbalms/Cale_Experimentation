"""Separate upstream, SiLU and product interactions on real projection inputs."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_lime as p
from experiments.cale import pivot_plum_path as path
from experiments.cale.causal_stats import check


def split(a, b, product):
    """Leading axis is origin, three singles, then joint. Preserve BF16 residual."""
    check(a.shape == b.shape == product.shape and a.shape[0] == 5, "five vertices")
    a, b, product = a.double(), b.double(), product.double()
    s = F.silu(a)
    da, db, ds = [v[1:4] - v[0] for v in (a, b, s)]
    A, B = a[0] + da.sum(0), b[0] + db.sum(0)
    U = s[4] * b[4] - F.silu(A) * B
    C = (F.silu(A) - s[0] - ds.sum(0)) * B
    X = ds.sum(0) * db.sum(0) - (ds * db).sum(0)

    def excess(z):
        return z[4] - z[0] - (z[1:4] - z[0]).sum(0)

    T = excess(product)
    R = excess(product - s * b)
    check(torch.allclose(T, U + C + X + R, atol=1e-10, rtol=1e-11), "product closure")
    return {"upstream": U, "curve": C, "cross": X, "total": T, "roundoff": R}


def vertices(layer, mixer, refs, ids):
    route = path.Route(layer, mixer, refs[0], ids)
    rows = {}
    for k, ref in zip(p.MASKS, refs, strict=True):
        z = route.trace(ref["z"])
        check(
            z["feature"].equal(ref["feature"])
            and z["product"].equal(ref["mid"][:, ids])
            and z["activated"].equal(
                path.operand(ref["act"][:, ids], ref["up"][:, ids])
            ),
            "live operands",
        )
        a, b = z["linear"].chunk(2, 1)
        rows[k] = torch.stack((a, b, z["product"]), -1)
    return torch.stack([rows[k] for k in p.MASKS], 1)


def parts(vertices):
    out = {}
    for mode, keys in p.ORIGINS.items():
        grid = vertices[:, [p.MASKS.index(k) for k in keys]].transpose(0, 1)
        out[mode] = split(*grid.unbind(-1))
    return out


def delete(mid, columns, effect):
    """Return the edit and undo by adding the actual change including rounding."""
    old = mid[:, columns].double()
    changed = mid.clone()
    changed[:, columns] = (old - effect).to(mid.dtype)
    diff = old - changed[:, columns].double()
    restored = changed.clone()
    restored[:, columns] = (changed[:, columns].double() + diff).to(mid.dtype)
    check(restored.equal(mid) and torch.isfinite(changed).all(), "product undo")
    return changed, restored, diff
