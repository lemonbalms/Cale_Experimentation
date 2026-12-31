"""Check every offline explorer control against the measured aggregates."""

import json
import shutil
import subprocess

import pytest

from experiments.cale import pivot_readbasis_compare as view


def test_every_measured_control():
    root = view.ROOT
    paths = [root / f"pivot-{k}.json" for k in ("lagflow", "readbasis")]
    if not all(p.is_file() for p in paths):
        pytest.skip("requires both results")
    a, b = (json.loads(f.read_bytes()) for f in paths)
    tpl = (root / "pivot-readbasis-compare.html.in").read_text()
    html = view.render(a, b, tpl)
    assert html == (root / "pivot-readbasis-compare.html").read_text()
    assert "__MEASURED__" not in html and "http" not in html
    data, heads = view.compact(a, b)
    assert len(data) == 16 and len(heads) == 9
    for j, (name, count, grid) in enumerate(data):
        assert len(grid) == 20 and grid[0][2] == 0
        if j % 2:
            assert grid[15][0] == 1 and grid[15][2] == count
        assert name
    if not shutil.which("node"):
        return
    before = """
const assert=require('node:assert/strict');
const elements=new Map();
function input(){return {selectedIndex:0,addEventListener(e,fn){this.fn=fn},setAttribute(){},classList:{toggle(){}}}}
const document={getElementById(id){if(!elements.has(id))elements.set(id,input());return elements.get(id)}};
document.getElementById('presets').children=Array.from({length:5},input);
"""
    after = """
for(let j=0;j<16;j++){
  ['goal','way','bg','part'].forEach((k,i)=>{el(k).selectedIndex=(j>>i)&1});
  for(let k=0;k<20;k++){
    for(let q=0;q<4;q++)el('b'+q).checked=(k>>q)&1;
    if(k<16)el('b0').fn();else chips[k-15].fn();
    const [x,y,m,a,t]=flows[j][2][k];
    assert.equal(el('results').innerHTML,
      stat("안쪽 경쟁자 R",val(x))+stat("반대 끝 경쟁자 R",val(y))+stat("같은 1위 변화 / 목표",m+" / "+flows[j][1])+stat("추가 1위 변화",a+"건"));
    assert(el('status').textContent.includes("동점 "+t+"건"));
  }
}
for(let j=0;j<9;j++)for(let k=0;k<2;k++){
  el('phrase').selectedIndex=Math.floor(j/3);
  el('role').selectedIndex=j%3;
  el('rival').selectedIndex=k;
  el('rival').fn();
  const a=el('bars').innerHTML;
  assert(!/NaN|undefined/.test(a+el('features').innerHTML));
  for(const x of panels[j][2][k])assert(a.includes("<b>"+val(x)+"</b>"));
  for(const x of panels[j][3])assert(el('errors').innerHTML.includes("<b>"+x+"건</b>"));
}
"""
    subprocess.run(
        ["node", "-"],
        text=True,
        input=before + html.split("<script>")[1].split("</script>")[0] + after,
        check=True,
    )
