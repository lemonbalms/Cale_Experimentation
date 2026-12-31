"""No individual scores or diagnostics on the native view."""

import json

import pytest

from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_view as view


def test_view_rejects_out_of_order_questions():
    wrong = {"row": 1, "placement": 0, "block": 1, "context": 0}
    with pytest.raises(ValueError, match="label mismatch"):
        view.payload({"spec": p.spec(), "rows": [wrong] * 96, "summary": [{}] * 3})


@pytest.mark.skipif(
    not (p.ROOT / "pivot-crossflow.html").exists(), reason="private output"
)
def test_reader_has_only_the_native_measurements():
    html = (p.ROOT / "pivot-crossflow.html").read_text()
    assert view.render() == html
    data = json.loads(html.split("const data=", 1)[1].split(";\n")[0])
    source = json.loads((p.ROOT / "pivot-crossflow.json").read_bytes())
    assert len(data["cells"]) == 96
    for x, r in zip(data["cells"], source["rows"], strict=True):
        for read in p.READS:
            for k, (delta, wins, lost, gained) in x[read]["arms"].items():
                assert delta == r[read]["native"]["means"][k]
                assert [wins, lost, gained] == [
                    r[read]["events"][k][field] for field in ("wins", "lost", "gained")
                ]
    assert all(
        s not in html
        for s in ("fp64", "<script src", "https://", "__DATA__", "safetensors")
    )
    source["summary"][1]["live"]["native"]["blocks"][0]["matrix"][2][2] += 1
    with pytest.raises(ValueError, match="self transfer"):
        view.payload(source)
