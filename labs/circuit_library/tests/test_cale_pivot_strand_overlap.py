import json

from experiments.cale import pivot_strand_overlap as r


def test_different_norms_preserve_stream_order_and_ties():
    assert r.energy([0.0] * 2048 + [1.0] * 2048 + [2.0] * 2048 + [0.0] * 2048) == [
        0.0,
        0.2,
        0.8,
        0.0,
    ]
    assert r.winner({"values": [[3, 3]], "top": [[32, 33]]}, 0) is None


def test_joint_switch_marginals_agree_with_each_independent_run():
    d = r.main()
    assert json.loads((r.p.ROOT / "pivot-strand-overlap.json").read_text()) == d
    for idx, (name, arm) in enumerate(
        [
            ("filament", "15"),
            ("tandem", "5"),
            ("filament", "axis"),
            ("spine", "axis.live0"),
        ]
    ):
        frames = json.loads((r.p.ROOT / f"pivot-{name}.json").read_text())["frames"]
        for panel, counts in d["counts"].items():
            assert sum(n for k, n in counts.items() if k[idx] == "1") == sum(
                x["T"]
                for k, f in frames.items()
                if k.startswith(panel) and k.endswith("last")
                for x in f["scores"][arm].values()
            )
