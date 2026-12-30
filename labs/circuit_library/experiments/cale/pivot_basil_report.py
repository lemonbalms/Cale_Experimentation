"""Apply the unchanged tests to the distractor panels with matched controls."""

import json

from experiments.cale import pivot_basil as p
from experiments.cale import pivot_thyme_report as prior

TOKENS = [
    "572a87e47a2d1b1b43b7cf71802ddea9263d5df89036adf95142c3d6687340ea",
    "98643125aee3c6d73cf4cb37a3e3395975ea59e1805b5b98e42029499955d03d",
    "7520ce891ae57c7b6871162345d2bb57c7c24ada8ec6ce0d0049bf1f4916709f",
]


def main(root=p.ROOT):
    return prior.main(root, plan=p, key="basil", number=549, tokens=TOKENS)


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
