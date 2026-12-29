from experiments.cale import pivot_figure as view


def test_viewer_generated_only_from_verified_shards():
    assert view.render() == (view.ROOT / "pivot.html").read_text()
    groups = view.build()
    assert len(groups) == 10
    assert (
        len({frozenset(w) for group in groups.values() for w in group["words"]}) == 768
    )
    assert not groups["264-o"]["pass"]
