"""Score 214 and 215 without pooling the intact two-fusion failure task into mediation."""

import json

from experiments.cale import single_data as data
from experiments.cale import single_plan as p
from experiments.cale import spacing_report as original


def report(root=p.ROOT):
    result = original.report(root, spec=p, reader=data, expected=9360)
    refs = data.preflight.read(root / "single-native.json")
    verdicts = [x["diagnostic"]["verdict"] for x in refs.values()]
    result["native_failure"] = {k: all(v[k] for v in verdicts) for k in verdicts[0]}
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
