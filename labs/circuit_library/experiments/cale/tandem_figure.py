"""A compact, lossless offline viewer for each matched quartet and each donor."""

import base64
import json

import numpy as np

from experiments.cale import preflight
from experiments.cale import tandem_data as data
from experiments.cale import tandem_plan as p
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

ORDER = [
    t.lookup(d, u, layout) for layout in t.LAYOUTS for d in p.MASKS for u in p.SITES
]


def pack(values):
    x = np.stack([v.reshape(-1, 4) for v in values], axis=1)
    bits = (x.astype("<f4").view("<u4") >> 16).astype("<u2")
    check(np.array_equal((bits.astype("<u4") << 16).view("<f4"), x), "precision loss")
    return base64.b64encode(bits).decode("ascii")


def payload():
    doc = preflight.read(p.ROOT / "tandem-audit.json")
    body = {
        "sites": p.SITES,
        "bits": p.MASKS,
        "layouts": t.LAYOUTS,
        "layers": p.LAYERS,
        "groups": {},
    }
    for group, pair in p.COHORTS.items():
        rows = [r for s in pair for r in p.m.p.generate(s)]
        record = {"layers": {}}
        for i in p.LAYERS:
            study = doc["cohorts"][group]["levels"][str(i)]
            raw, y, refs = data.gather(group, i)
            check(study["refs"] == refs, "wrong scores")
            if i == 19:
                record["original"] = pack([raw["base"]])
                record["rows"] = [
                    [r["id"], p.m.render(r, "tag"), *labels]
                    for r, labels in zip(
                        rows, np.stack(y, -1).reshape(-1, 3).tolist(), strict=True
                    )
                ]
            by = {}
            for layout in t.LAYOUTS:
                info = study["detail"][layout]
                obs = {d: t.events(raw, y, d, layout) for d in p.MASKS}
                check(obs == info["events"], "wrong counts")
                by[layout] = {
                    "counts": obs,
                    "status": {
                        k: {m: info["stats"][m][k] for m in t.METRICS}
                        for k in ("recovery", "label", "joint")
                    },
                }
            record["layers"][i] = {
                "scores": pack([raw[k] for k in ORDER]),
                "records": by,
            }
        body["groups"][group] = record
    return body


if __name__ == "__main__":
    src = (p.ROOT / "tandem_view.html.in").read_text()
    content = json.dumps(
        payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    (p.ROOT / "tandem.html").write_text(
        src.replace("__DATA__", content.replace("<", "\\u003c"))
    )
