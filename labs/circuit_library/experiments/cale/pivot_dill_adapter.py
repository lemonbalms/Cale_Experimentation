"""Attach a two-code bank to the shared expert without donor or counterfactual inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from experiments.cale import pivot_anise_math as coordinates
from experiments.cale.causal_stats import check


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Adapter:
    """Intervene on an explicitly selected position of each unpadded sequence."""

    @torch.inference_mode()
    def __init__(self, expert, path, expected):
        check(digest(path) == expected, "bank digest")
        src = load_file(str(path))
        check(set(src) == {"DB"}, "bank only")
        self.bank = src["DB"]
        check(
            self.bank.shape == (2, 4)
            and self.bank.dtype == torch.float64
            and torch.isfinite(self.bank).all(),
            "eight finite coordinates",
        )
        h = expert
        self.expert = h
        rows = torch.stack(
            [layer.weight[j] for j in (223, 140) for layer in (h.gate_proj, h.up_proj)]
        )
        self.basis = coordinates.axes(rows)[2]
        self.bank = self.bank.to(rows.device)
        check(
            torch.allclose(
                self.bank.norm(dim=-1),
                self.bank[0].norm().expand(2),
                rtol=1e-10,
                atol=0,
            )
            and self.bank[0].norm() > 0,
            "equal planned length",
        )

    @torch.inference_mode()
    def apply(self, x, letter):
        check(
            letter in ("D", "B")
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and x.shape[1] == self.basis.shape[1],
            "letter and hidden input",
        )
        origin = x.double()
        signal = (self.bank @ self.basis)[:, None, :].expand(2, len(x), -1)
        # B uses D as its fixed reference for native rounding, as in the experiment.
        return coordinates.match(origin, signal[:, None], x.dtype)[
            "DB".index(letter), 0
        ]

    def attach(self, letter, positions):
        def hook(module, args):
            check(len(args) == 1 and args[0].ndim == 2, "flattened expert input")
            x = args[0]
            y = x.clone()
            y[positions] = self.apply(x[positions], letter)
            return (y,)

        return self.expert.register_forward_pre_hook(hook)


@torch.inference_mode()
def verify(dest, packed, folder, job):
    from experiments.cale import pivot_anise_replay as a

    lm, head, _ = a.port.base.load(packed)
    ref = json.loads((dest / f"dill-{job}.json").read_bytes())
    source = dest / f"trace-{job}.json"
    check(digest(source) == ref["trace"], "trace")
    trace = json.loads(source.read_bytes())
    h = lm.layers[39].mlp.shared_expert
    adapter = Adapter(h, folder / "bank.safetensors", ref["library"]["bank"])
    for i, row in enumerate(ref["rows"]):
        path = folder / f"bounds-{job}-{i}.safetensors"
        check(digest(path) == trace["rows"][i]["sealed"], "sealed")
        with safe_open(
            str(path), framework="pt", device=str(head.weight.device)
        ) as data:
            # Read only the unedited native terminal state. No R or donor.
            native = {
                k: data.get_tensor("ref/" + k)
                for k in ("x", "shared", "gate", "z", "mlp_gain", "routed", "final")
            }
            token = data.get_tensor("tokens")[:, 5 * (i % 2)].long()
        inputs = native["x"].repeat_interleave(64, dim=0)
        original = h(inputs)
        pos = slice(63, None, 64)
        check(original[pos].equal(native["shared"]), "native shared")
        for letter in "DB":
            with adapter.attach(letter, pos):
                values = h(inputs)
            check(
                values.view(64, 64, -1)[:, :63].equal(
                    original.view(64, 64, -1)[:, :63]
                ),
                "unselected rows",
            )
            out = a.r.old.mix(native, values[pos], native)
            scores = a.m.vocab.pack(a.f.raw(lm, head, out), token)
            check(scores == row["native"]["arms"][0]["lib" + letter], "native bank")
        check(h(inputs).equal(original), "adapter removed")
    print(
        "verified adapter",
        job,
        len(ref["rows"]) * 128,
        ref["library"]["bank"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("dest", "packed", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    verify(**vars(cli.parse_args()))
