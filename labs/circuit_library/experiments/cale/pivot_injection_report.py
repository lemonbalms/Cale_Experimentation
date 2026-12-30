"""Recompute the independent shared-vector and gain-factor intervention."""

import json

from experiments.cale import pivot_dispatch_report as base
from experiments.cale import pivot_injection as p

COUNT = 4 * (3 + 2 * 11)


def contrasts(d):
    f, r, g, s, y, v = [d[k] for k in p.PATHS]
    signed = {
        "routed": r - f,
        "shared.alone": s - r,
        "shared.after": y - g,
        "gain.alone": g - r,
        "gain.after": y - s,
        "shared_over_gain": s - g,
        "interaction": y - g - s + r,
        "vector": v - r,
        "sigmoid": s - v,
        "vector_over_sigmoid": (v - r) - (s - v),
        "shared_and_gain": y - r,
    }
    return {
        "live": y,
        "fixed": f,
        "amplification": y - f,
        **{
            k + direction: sign * a
            for k, a in signed.items()
            for direction, sign in ((".up", 1), (".down", -1))
        },
    }


def verdict(ok, tests):
    result = {"valid": ok}
    for metric in ("margin", "wins"):

        def accept(key, metric=metric):
            return (
                tests[key + "." + metric]["pass"]
                and tests[key + ".adjusted." + metric]["pass"]
            )

        live = ok and accept("live")
        fixed = live and accept("fixed")
        amp = fixed and accept("amplification")
        out = {"live": live, "fixed": fixed, "amplification": amp}
        for direction in (".up", ".down"):
            for part in ("shared", "gain"):
                out[part + direction] = (
                    amp
                    and accept(part + ".alone" + direction)
                    and accept(part + ".after" + direction)
                )
            for name in (
                "routed",
                "interaction",
                "vector",
                "sigmoid",
                "shared_and_gain",
            ):
                out[name + direction] = amp and accept(name + direction)
        for a, b in (("shared", "gain"), ("vector", "sigmoid")):
            out[a + "_larger"] = out[a + ".up"] and accept(a + "_over_" + b + ".up")
            out[b + "_larger"] = out[b + ".up"] and accept(a + "_over_" + b + ".down")
        result.update({k + "." + metric: v for k, v in out.items()})
    return result


def main(root=p.ROOT):
    return base.evaluate(
        root, study=p, key="injection", effects=contrasts, count=COUNT, decide=verdict
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
