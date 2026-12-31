// Validate all controls and every displayed condition without network access.
const assert=require("node:assert/strict"),vm=require("node:vm"),fs=require("node:fs");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-newline.html","utf8");
const e={};
for(const [,id] of html.matchAll(/id="(\w+)"/g))
 e[id]={addEventListener(k,fn){this[k]=fn},querySelector(){return {focus(){}}}};
for(const [k,v] of Object.entries({panel:"0",head:"7",stage:"live",role:"value"}))e[k].value=v;
const ctx=vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",ctx)));
let rows=0,sites=0;
const fmt=x=>Math.abs(x)<.0005?"0.000":(x>0?"+":"")+x.toFixed(3);
for(const c of [0,1,2]) for(const h of ["7","6"]) for(const stage of ["pre","post","live","fixed"])
for(const role of ["value","key","both"]){
 for(const [k,v] of Object.entries({panel:c,head:h,stage,role})){
  e[k].value=String(v);e[k].change();
 }
 const s=data[c][stage][h];
 assert.equal(e.whole.textContent,fmt(s.ci.whole[1]));
 assert.equal(e.pass.textContent,s.verdict[role+".confirmed"]+" / 16");
 assert.equal(e.effect.textContent,["put","back"].map(mode=>fmt(s.ci[role+"."+mode+".late"][1])).join(" / "));
 const choices=Array.from(e.sites.innerHTML.matchAll(/data-site="([a-z]+)"/g),m=>m[1]);
 assert.equal(new Set(choices).size,7);
 for(const site of choices){
  e.sites.click({target:{closest:()=>({dataset:{site}})}});
  assert(e.limits.textContent.includes(fmt(s.ci[role+".back."+site][2])));
  if(s.answers){
   const a=s.recovery[role+"."+site];
   assert(e.undo.textContent.includes(a.lost+"개 중 "+a.back+"개"));
  }else assert(e.scores.textContent.includes("국소"));
  sites++;
 }
 assert.equal([...e.cells.innerHTML.matchAll(/data-row=/g)].length,16);
 for(const [row,x] of s.cells[role].entries()){
  e.cells.click({target:{closest:()=>({dataset:{row}})}});
  assert(e.why.textContent.includes(fmt(x.values[5])));
  assert.equal(e.why.textContent.includes("모든 기준"),x.flags.every(Boolean));
  rows++;
 }
}
assert.equal(sites,504);assert.equal(rows,1152);
console.log("PASS",sites,"positions and",rows,"condition changes");
