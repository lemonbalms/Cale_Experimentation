// Run the offline report over every selection and compare with the source aggregates.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const root = process.argv[2] || path.resolve(__dirname, "../experiments/cale");
const file = ext => fs.readFileSync(path.join(root, "pivot-initials" + ext), "utf8");
const fresh = JSON.parse(file(".json"));
const history = JSON.parse(file("-replay.json"));
const code = file(".html").match(/<script>([\s\S]+)<\/script>/)[1];
const nodes = {};
const elements = id => nodes[id] ??= {
  selectedIndex: 0,
  addEventListener(key, action) {
    assert.equal(key, "change");
    this.refresh = action;
  }
};
vm.runInNewContext(code, {document:{getElementById: elements}}, {timeout:1500});
let n=0;
for (let i=0;i<8;i++) for (let s=0;s<2;s++) {
  const cell=fresh.cells[i];
  for (const [k,j] of Object.entries({ctx:i>>2,word:(i>>1)&1,cue:i&1,side:s})) {
    nodes[k].selectedIndex=j;
    nodes[k].refresh();
  }
  const v=cell.choices.sides[s];
  for(const k of ["U","C"]) assert(nodes.cards.innerHTML.includes(v.native[k][0]+" → "+v.donor[k][0]));
  assert(nodes.prompt.innerHTML.includes(s ? "capital → uppercase" : "uppercase → capital"));
  for(const [k,x] of Object.entries(cell.paths[s].values)) {
    if(/^~?word/.test(k)) assert(nodes.layers.innerHTML.includes(x.value.toFixed(3)));
  }
  for (let j=0;j<5;j++) {
    nodes.cohort.selectedIndex=j;
    nodes.cohort.refresh();
    const h=j?history.absent.groups[j-1]:history.absent.pooled;
    const r=h.sides[0].choices.donor;
    assert(nodes.old.innerHTML.includes(h.n+"쌍"));
    assert(nodes.where.textContent.includes(r.oldCorrect+"건은 정답"));
    assert(nodes.where.textContent.includes(r.oldToC+"건은 C"));
    assert(!/undefined|NaN|Infinity/.test(JSON.stringify(nodes)));
    n++;
  }
}
assert.equal(n,80);
console.log("PASS",n,"selections");
