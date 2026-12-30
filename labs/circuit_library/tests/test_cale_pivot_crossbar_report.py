import json

import numpy as np
import pytest

from experiments.cale import pivot_crossbar_report as c


def fixture(name, i_gain, j_gain):
    table = {}
    for key in c.SCORES:
        value = 0
        if key.isdecimal():
            value = i_gain * int(key[0]) + j_gain * int(key[1])
        if key.endswith("1") and not key.isdecimal():
            value = 1
        if name.endswith("insert"):
            value = -value
        table[key] = {k: np.full((96, 2), value) for k in ("lead", "diff")}
    return {name: table}


@pytest.mark.parametrize("name", c.m.ARMS)
def test_source_and_reader_are_not_transposed_even_on_restore(name):
    for x, y in ((1, 0), (0, 2), (2, 3)):
        terms = c.contrasts(fixture(name, x, y), fixture(name, 0, 0), name)

        def term(k, terms=terms):
            return terms[name + "." + k + ".margin"][0]

        assert (term("inlet.1.lead.1") == x * 2).all()
        assert (term("reader.2.lead.1") == y * 2).all()
        assert (term("diagonal.cue.base") == 3 * (x + y)).all()
        assert (term("weight.diff.33") == 3 * (x + y) - 1).all()


def test_recompute_all_crosses_and_keep_weak_reader_separate():
    root = c.p.ROOT
    d = json.loads((root / "pivot-crossbar.json").read_text())
    assert d == c.main() and d["tests"] == 1248
    for k in ("inlet", "reader"):
        if d["verdict"][k]:
            assert d["verdict"][k + ".3"]
    for key, x in d["cells"].items():
        if key.endswith("last"):
            assert len(x["comparisons"]) == 308 and len(x["strict"]) == 4
            assert all(
                not v["path"]
                or v["rank"]
                and v["diagonal"]
                and v["geometry"]
                and v["eligible"]
                for v in x["tests"].values()
            )
    row = json.loads((root / "pivot-396/crossbar-0.json").read_text())["rows"][0]
    c.validate(row)
    row["0.restore"]["scores"].pop("21")
    with pytest.raises(ValueError, match="full crossing"):
        c.validate(row)
