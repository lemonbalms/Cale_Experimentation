// Check all 384 combinations in the standalone reader.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-estuary.html","utf8");
const e={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 e[id]={addEventListener(t,fn){assert.equal(t,"change");this.change=fn}};
}
const ctx=vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",ctx)));
let n=0;
for(const c of [0,1,2]) for(const r of ["live","fixed"]) for(const b of ["raw","within","peer","active"]){
 for(const [k,v] of Object.entries({context:c,read:r,bar:b})){
  e[k].value=String(v); e[k].change();
 }
 const panel=data[c],q=panel[r].verdict[b];
 assert(e.status.textContent.includes(q.ordered+" / 16"));
 assert.equal(e.status.textContent.includes("주 검증"),c===0&&b==="peer"&&r==="live");
 assert.equal(e.cell.innerHTML.match(/<option/g).length,16);
 assert.equal(e.factors.innerHTML.match(/<tr>/g).length,6);
 assert.equal(e.bars.innerHTML.match(/class="delta"/g).length,5);
 for(const [i,x] of panel.cells.entries()){
  e.cell.value=String(i); e.cell.change();
  assert(e.selection.textContent.includes(x.word+" · "+x.code));
  assert.equal(e.cases.innerHTML.match(/<tr>/g).length,5);
  const slot=x.cue==="first"?0:1;
  assert.equal([...e.flow.innerHTML.matchAll(/<b>(\w)<\/b>/g)].map(m=>m[1]).join(""),x.code[slot]+x.sources[2].code[slot]);
  for(const [j,k] of ["home","same","reversed","novel","novelRev"].entries()){
    const a=x.sources[j],t=x[r].tests[k][b];
    assert(e.cases.innerHTML.includes([a.code,a.hits.join(" / "),x[r].means[k].toFixed(3),!x.ready[k]?"보류":t[0]?"양수":t[1]?"음수":"미달"].join("</td><td>")));
    assert(e.bars.innerHTML.includes(panel.ci[r+"."+k][1].toFixed(3)));
  }
  assert(!/undefined|NaN|Infinity/.test(JSON.stringify(e))); n++;
 }
}
assert.equal(n,384);
console.log("PASS",n,"offline selections");
