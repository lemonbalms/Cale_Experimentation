const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const page = fs.readFileSync("experiments/cale/pivot-split.html", "utf8");
const raw = page.split('type="application/json">')[1].split("</script>")[0];
const nodes = Object.fromEntries([...page.matchAll(/ id="(\w+)"/g)].map(m => [m[1], {}]));
nodes.raw.textContent = raw;
nodes.study.value = "338";
nodes.cue.value = "1";
nodes.role.value = "0";
const script = page.split("<script>")[1].split("</script>")[0];
vm.runInNewContext(script, { document: { getElementById: id => nodes[id] } });
let count = 0;
for (const [study, d] of Object.entries(JSON.parse(raw))) {
  nodes.study.value = study;
  nodes.study.onchange();
  nodes.prev.onclick();
  assert.equal(nodes.index.value, "95");
  nodes.next.onclick();
  assert.equal(nodes.index.value, "0");
  for (let i=0; i<96; i++) {
    nodes.index.value = String(i);
    for (const r of [0, 1]) for (const c of [0, 1]) {
      nodes.role.value = String(r);
      nodes.cue.value = String(c);
      nodes.cue.onchange();
      assert(nodes.word.innerHTML.includes("<b>"+d.pairs[i][r][3*c]+"</b>"));
      const lines = nodes.result.innerHTML.split("</tr>").slice(0,-1);
      assert.equal(lines.length, 17);
      assert.equal(nodes.chart.innerHTML.split('class="bar"').length-1,+study<340?6:8);
      assert(nodes.totals.textContent.includes("96문항"));
      assert(!/NaN|undefined/.test(nodes.chart.innerHTML));
      lines.forEach((line, j) => {
        const id = d.top[i][j*4+r*2+c];
        const token = id===null ? "동점" : id>=32&&id<58 ? String.fromCharCode(id+33) : "#"+id;
        assert(!line.includes("undefined"));
        assert(line.includes("<td>"+token+"</td>"));
        assert(line.includes("<td>"+d.margin[i][j][r][c].toFixed(2)+"</td>"));
        count++;
      });
    }
    nodes.next.onclick();
  }
}
assert.equal(count, 26112);
nodes.index.value="67";
nodes.study.value="338";
nodes.study.onchange();
assert.equal(nodes.index.value,"67");
const initial = nodes.word.innerHTML;
nodes.compare.onclick();
assert.equal(nodes.study.value, "340");
assert.equal(nodes.index.value, "67");
assert.equal(nodes.word.innerHTML, initial);
nodes.compare.onclick();
assert.equal(nodes.study.value, "338");
console.log("verified", count);
