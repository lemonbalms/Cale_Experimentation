import json
import shutil
import subprocess

import pytest

from experiments.cale import pivot_readpair_view as v


def test_aggregate_files_and_interactions():
    result = v.ROOT / "pivot-readpair.json"
    if not result.exists():
        pytest.skip("rebuild the result first")
    data = json.loads(result.read_bytes())
    tpl = (v.ROOT / "pivot-readpair.html.in").read_text()
    page = v.render(data, tpl)
    assert page == (v.ROOT / "pivot-readpair.html").read_text()
    assert v.tabulate(data) == (v.ROOT / "PIVOT_READPAIR_TABLES.md").read_text()
    assert "__RESULTS__" not in page and "https://" not in page
    for lang, (lost, entries) in zip(
        ("ko", "en"), v.compact(data)["heads"], strict=True
    ):
        assert lost == data["joint"][lang]["lostA"]
        assert len(entries) == 19 and entries[1][0] == "2–3"
        assert all(len(entry[4]) == 6 for entry in entries)
    if not shutil.which("node"):
        return
    script = page.split("<script>")[1].split("</script>")[0]
    before = """
const assert=require('node:assert/strict');
const tags=new Map();
const document={getElementById(id){
  if(!tags.has(id))tags.set(id,{selectedIndex:0,value:4,addEventListener(e,f){this.fn=f}});
  return tags.get(id);
}};
"""
    after = """
for(let i=0;i<2;i++)for(let j=0;j<3;j++)for(let k=0;k<2;k++){
    el('lang').selectedIndex=i;
    el('role').selectedIndex=j;
    el('metric').selectedIndex=k;
    el('metric').fn();
    const html=el('heads').innerHTML;
    assert.equal(html.split('</tr>').length,20);
    assert(!/NaN|undefined/.test(html));
    assert(html.includes(data.heads[i][1][1][4][j*2+k][0].toFixed(3)));
}
for(let j=2;j<=6;j++){
  el('level').value=j;
  el('level').fn();
  assert.equal(el('bias').innerHTML.split('</tr>').length,7);
  assert(el('bias').innerHTML.includes('<td>'+data.gaps[j-2][1][0]+'</td>'));
}
"""
    subprocess.run(["node", "-"], text=True, input=before + script + after, check=True)
