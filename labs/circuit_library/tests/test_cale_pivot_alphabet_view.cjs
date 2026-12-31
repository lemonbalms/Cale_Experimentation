// Compare every view with the measurements embedded in the local page.
const assert=require("node:assert/strict"),vm=require("node:vm"),fs=require("node:fs");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-alphabet.html","utf8");
const e={};
for(const [,id] of html.matchAll(/id="(\w+)"/g))
 e[id]={addEventListener(k,fn){this[k]=fn}};
for(const [k,v] of Object.entries({panel:"0",metric:"put",stage:"live"}))e[k].value=v;
const ctx=vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",ctx)));
const fmt=x=>Math.abs(x)<.0005?"0.000":(x>0?"+":"")+x.toFixed(3);
let n=0;
for(const panel of [0,1,2]) for(const stage of ["live","fixed"])
for(const metric of ["put","back","whole","gap","margin"]){
  for(const [k,v] of Object.entries({panel,metric,stage})){
    e[k].value=String(v);e[k].change();
  }
  const s=data.groups[panel][stage];
  for(const k of ["restore","cut","only"])assert.equal(e[k].textContent,fmt(s.ci[metric+".value."+k][1]));
  assert.equal([...e.scores.innerHTML.matchAll(/<tr>/g)].length,7);
  assert.equal([...e.checks.innerHTML.matchAll(/<tr>/g)].length,9);
  assert(e.verdict.textContent.endsWith(s.decisions[metric].confirmed+" / 16"));
  assert(e.joint.textContent.includes(s.joint+"/16"));
  assert(e.contrast.textContent.includes(fmt(s.ci[metric+".contrast.loss"][1])));
  n++;
}
assert.equal(n,30);
console.log("PASS",n,"weight comparisons");
