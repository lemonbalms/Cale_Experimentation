// Enumerate every offline combination without injecting the report into a browser.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-tributary.html","utf8");
const e={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 e[id]={addEventListener(type,fn){assert.equal(type,"change");this.change=fn}};
}
const scope=vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],scope);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",scope)));
let count=0;
for(const context of [0,1,2]) for(const kind of ["original","mixed","all"]){
 for(const read of ["live","fixed"]) for(const size of [1,4]){
  for(const [k,v] of Object.entries({context,scope:kind,read,size})){
   e[k].value=String(v);
   e[k].change();
  }
  const p=data.panels[context][kind];
  assert.equal(e.heads.innerHTML.match(/class="head pick"/g).length,size);
  assert.equal(e.heads.innerHTML.match(/class="head peer"/g).length,size);
  assert.equal(e.cell.innerHTML.match(/<option/g).length,p.n);
  assert(e.overview.innerHTML.includes(p[read][size].weight+" / "+p.n));
  assert(e.recover.textContent.includes("새 손실은 선택군 "+p.recovery[read][size].newLoss+"건"));
  assert.equal(e.primary.textContent.startsWith("주 검증"),context===0&&kind==="original"&&read==="live");
  for(const [j,i] of p.indices.entries()){
   e.cell.value=String(j);
   e.cell.change();
   const c=data.cells[i],r=c[read];
   assert(e.outcome.textContent.includes(c.quarters.join(", ")));
   assert.equal(e.rows.innerHTML.match(/<tr>/g).length,5);
   for(const act of ["put","omit","block"]){
    const k=size+act,x=r.effects[k];
    assert(e.effects.innerHTML.includes(p.ci[read+"."+k][1].toFixed(3)));
    assert(e.rows.innerHTML.includes([x.mean.toFixed(3),...r.events[k]].join("</td><td>")));
    assert(e.controls.innerHTML.includes([x.peerMean,x.maxWithin,x.maxBetween].map(a=>a.toFixed(3)).join("</td><td>")));
   }
   assert(!/undefined|NaN|Infinity/.test(JSON.stringify(e)));
   count++;
  }
 }
}
assert.equal(count,768);
console.log("PASS",count,"offline selections");
