"""Edit only detached output matrices, then replay the unmodified kernels."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_palm as p
from experiments.cale.causal_stats import check


def project(W, u, chunk=8):
    """Return BF16 interventions and realized geometry per expert, including rounding."""
    check(
        W.ndim == 3 and W.shape[1] == len(u) and abs(float(u.norm()) - 1) < 1e-9,
        "weight basis",
    )
    d = u.view(-1, 2)
    v = torch.stack((d[:, 1], -d[:, 0]), -1).flatten()
    copies = {k: torch.empty_like(W, requires_grad=False) for k in p.EDITS}
    stats = []
    for j in range(0, len(W), chunk):
        s = slice(j, j + chunk)
        w = W[s].detach().double()
        a = u @ w
        deltas = []
        for key, direction in zip(p.EDITS, (-u, v, -v), strict=True):
            copies[key][s].copy_(w + direction[None, :, None] * a[:, None, :])
            deltas.append((copies[key][s].double() - w).flatten(1))
        delta = torch.stack(deltas, 1)
        gram = delta @ delta.transpose(1, 2)
        remaining = u @ copies["cut"][s].double()
        stats.append(
            torch.cat(
                [
                    gram.flatten(1),
                    a.square().sum(1, keepdim=True),
                    remaining.square().sum(1, keepdim=True),
                ],
                1,
            )
        )
    return copies, torch.cat(stats).tolist()


def hidden(ex, x):
    g, u = torch.bmm(x.expand(len(ex.gu), -1, -1), ex.gu.transpose(1, 2)).chunk(2, -1)
    return F.silu(g) * u


def choose(outputs, ids):
    return outputs[ids, torch.arange(len(ids), device=ids.device)[:, None]]


def pool(values, ref):
    from transformers.integrations.moe import _weighted_sum

    return _weighted_sum(values, ref["weight"]).to(ref["x"].dtype)


def score(values, ref, u, ends):
    ids = ref["ids"].long()
    check((ids.sort(dim=1).values.diff(dim=1) > 0).all(), "unique routes")
    projected = (
        (values.double() @ u) * ref["weight"].double() * (ends.double() - 33)[:, None]
    )
    return projected.new_zeros((len(ids), 256)).scatter_(1, ids, projected).cpu().sum(0)


def features(ex, refs):
    mid = [hidden(ex, t["x"]) for t in refs]
    choices = []
    routes = {}
    for i, m in enumerate(mid):
        outputs = torch.bmm(m, ex.down.transpose(1, 2))
        for j, ref in enumerate(refs):
            values = choose(outputs, ref["ids"])
            routes[i + 2 * j] = pool(values, ref)
            if i == j:
                check(routes[3 * i].equal(ref["routed"]), "route replay")
                choices.append(values)
    return mid, choices, routes


def shared(mid, W):
    return F.linear(mid.repeat(64, 1), W)[:64].clone()


def variants(original, edit, mask):
    return {
        "routed": edit,
        "eight": torch.where(mask, edit, original),
        "others": torch.where(mask, original, edit),
    }


class Banks:
    def __init__(self, ex, H, u, selected):
        self.selected = torch.zeros(len(ex.down), dtype=torch.bool, device=u.device)
        self.selected[selected] = True
        check(
            self.selected.sum() == 8
            and len(ex.down) == 256
            and ex.down.dtype == H.dtype == torch.bfloat16,
            "bank",
        )
        self.shared, s = project(H[None], u)
        self.routed, r = project(ex.down, u)
        self.stats = {"shared": s, "routed": r}

    def replay(self, ex, H, ref, mid, original, verify=False):
        ids = ref["ids"]
        mask = self.selected[ids].unsqueeze(-1)
        for key in p.EDITS:
            W = self.routed[key]
            edit = choose(torch.bmm(mid, W.transpose(1, 2)), ids)
            choices = variants(original, edit, mask)
            if verify:
                for k in ("eight", "others"):
                    which = self.selected if k == "eight" else ~self.selected
                    mixed = torch.where(which[:, None, None], W, ex.down)
                    check(
                        choose(torch.bmm(mid, mixed.transpose(1, 2)), ids).equal(
                            choices[k]
                        ),
                        "mixed projection",
                    )
                    del mixed
            r = {k: pool(v, ref) for k, v in choices.items()}
            a = shared(ref["mid"], self.shared[key][0])
            for k in p.BANKS:
                yield (
                    k,
                    key,
                    r.get("routed" if k == "all" else k, ref["routed"]),
                    a if k in ("all", "shared") else ref["shared"],
                )
        check(
            shared(ref["mid"], H).equal(ref["shared"])
            and pool(choose(torch.bmm(mid, ex.down.transpose(1, 2)), ids), ref).equal(
                ref["routed"]
            ),
            "original projections after edits",
        )
