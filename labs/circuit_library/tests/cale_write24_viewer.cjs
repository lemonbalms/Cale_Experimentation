// Decode the actual offline page and verify every A-D score against raw trials.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const root = "experiments/cale/";
const json = name => JSON.parse(fs.readFileSync(root + name, "utf8"));
const page = fs.readFileSync(root + "write24.html", "utf8");
const dom = Object.fromEntries([...page.matchAll(/id="([a-z]+)"/g)].map(m => [m[1], {}]));
dom.data.textContent = page.split('id="data">')[1].split("</script>")[0];
dom.index.value = 1;
dom.layout.value = "live";
dom.group.value = "207";
const script = page.split("<script>")[1].split("</script>")[0];
const api = vm.runInNewContext(script + "\n({read,classify,data,winner})",
  {atob, document: {getElementById: id => dom[id]}});
const audit = json("write24-context.json");
assert.equal(api.winner([1,1,0,0]), 4);
dom.prev.onclick();
assert.equal(dom.index.value, 3072);
dom.next.onclick();
assert.equal(dom.index.value, 1);
let checked = 0;
for (const [g, seeds] of Object.entries({206:[280320,280322],207:[280324,280331]})) {
  const rows = api.data.groups[g].rows;
  const ids = new Map(rows.map((row,i) => [row[0],i]));
  assert.equal(ids.size,3072);
  const seen = new Set();
  for (const seed of seeds) for (let j=0; j<3; j++) {
    const src = json("write24-"+seed+"-"+j+".json");
    for (const [n, id] of src.ids.entries()) {
      const i = ids.get(id);
      assert.ok(i!==undefined && !seen.has(i));
      seen.add(i);
      const [,list,letters,options,t,suffix] = rows[i];
      assert.equal(letters[options.indexOf(list[suffix ? 3 : 0])],"ABCD"[t]);
      assert.equal(rows[i^1][4], t^1);
      for (const layout of api.data.layouts) for (let k=0; k<8; k++) {
        const key = (layout.startsWith("lock")?"lock.":"live.")+"m"+k+
          (layout.endsWith("fixed")?".fixed":"");
        const result = api.read(g,layout,i,k);
        assert.deepEqual([...result],src.scores[src.keys.indexOf(key)][n]);
        checked += result.length;
      }
    }
  }
  assert.equal(seen.size,3072);
  for (const l of api.data.layouts) {
    dom.group.value = g;
    dom.layout.value = l;
    dom.group.onchange();
    const ref = audit.groups[g].pooled.layouts[l];
    const items = rows.map((_,i)=> api.classify(g,l,i));
    assert.equal(items.filter(v=>v.stable).length, ref.all_four.inputs);
    assert.equal(items.filter(v=>v.endpoints).length, ref.endpoints.inputs);
    dom.stable.onclick();
    assert.ok(items[dom.index.value-1].stable);
    dom.miss.onclick();
    const v = items[dom.index.value-1];
    if (ref.interior_failure.inputs) assert.ok(v.endpoints && !v.stable);
    assert.doesNotMatch(dom.grid.innerHTML + dom.scores.innerHTML,/undefined|NaN/);
  }
}
assert.equal(checked,786432);
console.log(checked,"scores verified");
