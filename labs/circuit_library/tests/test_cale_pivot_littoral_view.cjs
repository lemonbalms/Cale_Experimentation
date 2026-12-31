// Read the generated page offline. The expected numbers come from the payload.
const assert = require("node:assert/strict");
const fs = require("node:fs"), vm = require("node:vm");
const html = fs.readFileSync(process.argv[2] || "experiments/cale/pivot-littoral.html", "utf8");
const e = {};
for (const [,id] of html.matchAll(/id="(\w+)"/g)) {
  e[id] = {addEventListener(type,fn){this[type]=fn},querySelector(){return {focus(){}}}};
}
const ctx = vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data = JSON.parse(JSON.stringify(vm.runInContext("data",ctx)));
const fmt = (n,d=3)=>Math.abs(n)<.5*Math.pow(.1,d)?(0).toFixed(d):(n>0?"+":"")+n.toFixed(d);
let locations=0, regions=0;
for(const c of [0,1,2]) for(const h of ["6","7"]) for(const r of ["live","pre","post","fixed"])
for(const s of ["pre","post"]) for(const [i,role] of ["key","value","both"].entries()){
  for(const [key,val] of Object.entries({panel:c,head:h,stage:r,phase:s,role})){
    e[key].value=String(val);e[key].change();
  }
  const z=data.groups[c][r][h],x=data.screen[h+s].panels[c];
  assert.equal(e.passes.textContent,z.verdict.reversal+" / 16");
  assert.equal(e.sign.textContent,fmt(z.ci.wholeBefore[1])+" → "+fmt(z.ci.wholeAfter[1]));
  assert.equal(e.dominance.textContent,z.verdict[role+".path.border"]+" / 16");
  const all=Array.from(e.effects.innerHTML.matchAll(/data-region="([a-z]+)"/g),m=>m[1]);
  assert.equal(new Set(all).size,10);
  for(const region of all){
    e.effects.click({target:{closest:()=>({dataset:{region}})}});
    assert(e.detail.textContent.includes(fmt(z.ci[role+".put."+region][0])));
    if(z.answers){
      const t=z.recovery[role+"."+region];
      assert(e.restored.textContent.includes(t.lost+"개 중 "+t.back+"개"));
    }else assert(e.answers.textContent.includes("선택하면"));
    regions++;
  }
  for(let pos=23;pos<64;pos++){
    e.sites.click({target:{closest:()=>({dataset:{pos}})}});
    assert(e.picked.textContent.startsWith(pos+"번"));
    assert.equal(e.picked.textContent.includes("줄바꿈"),[34,38,58,61].includes(pos));
    assert(e.single.textContent.includes(fmt(x.effects[i][0][pos-23],4)+" / 복원 "+fmt(x.effects[i][1][pos-23],4)));
    assert(e.signal.textContent.endsWith(fmt(x.terms[pos],5)));
    locations++;
  }
  e.winner.click();
  assert(e.picked.textContent.startsWith(data.screen[h+s].transfer[role].position+"번"));
}
assert.equal(regions,1440);assert.equal(locations,5904);
console.log("PASS",regions,"region and",locations,"token selections");
