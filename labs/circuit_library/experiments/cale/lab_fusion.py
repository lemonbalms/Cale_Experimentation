"""Post-hoc numerical control. Execute on stdin from the unmodified bundle folder."""

import json
import time
from pathlib import Path

import torch


def fused(self, x, index, weights):
    from transformers.integrations.moe import _grouped_linear, _unsort, _weighted_sum

    k = index.shape[1]
    ordered, perm = index.flatten().sort()
    ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(
        0, dtype=torch.int32
    )
    gu = torch.cat([self.project(key, self.lookup) for key in ("gate", "up")], 1)
    gate, up = _grouped_linear(x[perm // k], gu, ends).chunk(2, -1)
    del gu
    z = torch.nn.functional.silu(gate) * up
    per = x.size(0) // len(self.active)
    m = torch.as_tensor(self.active, device=x.device)[perm // (k * per)]
    z.mul_(self.masks[m, ordered])
    down = self.project("down", self.lookup).transpose(1, 2).contiguous()
    y = _unsort(_grouped_linear(z, down, ends), perm)
    return _weighted_sum(y.view(*index.shape, -1), weights).to(x.dtype)


@torch.inference_mode()
def main():
    import lab_runtime as runtime

    root = Path.cwd()
    runtime.Experts.forward = fused
    m, t, c = runtime.load(root)
    rows = runtime.read(root.parent / "ordered-inputs.json")

    def size(r):
        return len(
            t.apply_chat_template(
                [{"role": "user", "content": runtime.router.text(r)}],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="off",
                return_dict=False,
            )
        )

    start = time.monotonic()
    result = {}
    for j in range(3):
        part = sorted(rows[j::3], key=size)
        for i in range(0, len(part), 24):
            batch = runtime.batch(m, t, c, part[i : i + 24], always=True)
            result.update(
                {r["id"]: r["answer"] for r in batch if r["id"].startswith("test-")}
            )
        print("fused", j, len(result), round(time.monotonic() - start, 2), flush=True)
    with (root.parent / "fusion.json").open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
