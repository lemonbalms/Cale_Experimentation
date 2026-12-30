// Compare every displayed score against the published offline reports.
const fs = require("node:fs"), assert = require("node:assert/strict"), vm = require("node:vm");
const base = "experiments/cale/pivot-";
const html = fs.readFileSync(base+"atlas.html", "utf8");
const atlas = JSON.parse(fs.readFileSync(base+"atlas.json"));
const tally = JSON.parse(fs.readFileSync(base+"tally.json"));
const spec = JSON.parse(fs.readFileSync(base+"atlas-specificity.json"));
const el = Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m => [m[1], {value:"0"}]));
el.data.textContent = html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0], {
  document: {getElementById: k => el[k]}
});
function show(key,value) {
  el[key].value = String(value);
  el[key].onchange();
}
function rows(element) {
  return element.innerHTML.split(/<tr[^>]*>/).slice(1).map(row =>
    Array.from(row.matchAll(/<td[^>]*>(.*?)<\/td>/g),m=>m[1]));
}
const label = x => x == null || x < 0 ? "동점" : x>=32 && x<58 ? String.fromCharCode(x+33) : "#"+x;
const check = (v,n) => assert(Math.abs(Number(v)-n) <= .0005001, String([v,n]));
for (const [i,row] of tally.cases.entries()) {
  show("item",i);
  assert(el.base.textContent.includes(row.word.split("").join("  ")));
  const table = rows(el.traces);
  assert.equal(table.length,5);
  for(const [k,mode] of ["native","swap","first","restore","grid"].entries()) {
    for(const [j,side] of ["screen","company"].entries()) {
      const [winner,gap]=table[k][1+j].split("　");
      const v=row.outcome[side+"."+mode];
      assert.equal(winner,label(v.winner));
      check(gap,v.lead);
    }
  }
}
let views = 0, n = 0;
for (const cohort of Object.values(atlas.cohorts)) for (const group of Object.values(cohort)) {
  show("panel",n++);
  assert(el.checks.textContent.includes("원본 기준 통과"));
  assert(el.checks.textContent.includes((100*group.max_local_error).toFixed(2)+"%"));
  assert(el.checks.textContent.includes((100*group.max_injection_error).toFixed(2)+"%"));
  assert.equal(el.checks.textContent.includes("판정 보류"),!group.qualified);
  const bars=Array.from(el.bars.innerHTML.matchAll(/<b>(.*?)<\/b>/g),m=>m[1]);
  assert.equal(bars.length,12);
  [1,2,3,5,6,7,8,9,10,11,12,13].forEach((k,i)=>check(bars[i],group.mean[atlas.recorded_conditions[k]]));
  for (const [i,entry] of group.cases.entries()) {
    show("example",i);
    for (let j=0;j<3;j++) {
      show("donor",j);
      assert(el.path.textContent.includes(entry.word.split("").join(" ")));
      assert(el.path.textContent.endsWith(entry.donors[j]));
      const table=rows(el.results);
      assert.equal(table.length,16);
      table.forEach((cells,k)=>{
        assert.equal(cells[1],label(entry.winner[k][j]));
        check(cells[2],entry.lead[k][j]);
        check(cells[3],entry.response[k][j]);
      });
      views++;
    }
  }
}
for(let i=0;i<2;i++){
  show("bank",i);
  const cells=Array.from(el.matrix.innerHTML.matchAll(/<span[^>]*>(.*?)<\/span>/g),m=>m[1]);
  assert.equal(cells.length,64);
  atlas.code.cos[i].flat().forEach((v,j)=>assert.equal(cells[j],v.toFixed(2)));
}
assert.equal(views,4608);
assert.equal(rows(el.pairs).length,8);
for (const [letter,yes,no,verdict] of rows(el.pairs)) {
  assert.equal(verdict, spec.letters[letter] ? "통과":"미달");
  for (const key in spec.pairs) if (key[0]===letter) {
    assert.equal(yes.includes(key[1]),spec.pairs[key]);
    assert.equal(no.includes(key[1]),!spec.pairs[key]);
  }
}
console.log("Verified",tally.cases.length,"paired records,",views,"views,",views*16,"score rows and 128 cosines.");
