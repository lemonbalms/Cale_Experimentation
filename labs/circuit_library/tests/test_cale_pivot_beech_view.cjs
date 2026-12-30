// Compare all displayed dose and transfer comparisons to the archived report without a browser.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-beech."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=k=>Array.from(fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
let checks=0;

for(const group of ["primary","repeat","BD"])for(const dose of ["pulse","reverse","core","cross"])for(const metric of ["S","C","CA","margin","win"])
for(const cue of ["first","last"])for(const part of ["pair","58","82","foreign"])for(const row of ["S","C"])for(const operand of ["82","58"]){
  for(const [id,v] of Object.entries({group,dose,metric,cue,part,row,operand}))fake[id].value=v;
  if(!checks)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
  else fake.dose.change();
  const prefix=group+"."+dose+".";
  const f=v=>metric==="win"?(v*100).toFixed(2)+"%p":fmt(v);
  const matrix=Array.from(fake.matrix.innerHTML.matchAll(/<strong>([^<]+)<\/strong>/g),m=>m[1]);
  assert.deepEqual(matrix,[["first","pair"],["first","foreign"],["last","foreign"],["last","pair"]].map(([q,k])=>f(report.intervals[prefix+q][k+"."+metric][0])));
  const cards=report.intervals[prefix+"split"];
  for(const name of ["donor","host"])assert.equal(fake[name].textContent,f(cards[name+"."+metric][0]));
  const bars=Array.from(fake.bars.innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
  assert.deepEqual(bars,["ideal.","down.","frozen.","mixed.",""].map(z=>fmt(report.intervals[prefix+cue][part+"."+z+row][0])));
  const products=Array.from(fake.products.innerHTML.matchAll(/<strong>([^<]+)<\/strong>/g),m=>m[1]);
  assert.deepEqual(products,["ff","fl","lf","ll"].map(k=>fmt(report.intervals[group+".operands"][k+"."+operand][0])));
  const points=Object.entries(report.frames).filter(([k])=>k.startsWith(group+".")).map(([,v])=>v.cues[cue].arms[dose].outcomes);
  const table=cells("wins");
  const names=dose==="pulse"?["pair","foreign","remove","repair"]:["pair","foreign","remove"];
  assert.equal(table.length,names.length*6);
  for(const [j,n] of names.entries()){
    assert.deepEqual(table.slice(j*6+1,j*6+6),["before","after","lost","gained","ties"].map(k=>String(points.reduce((t,p)=>t+p[n][k],0))));
  }
  for(const v of Object.values(fake))assert.doesNotMatch((v.textContent||"")+(v.innerHTML||""),/undefined|NaN|Infinity/);
  checks++;
}
assert.equal(checks,1920);console.log(checks,"crossovers verified");
