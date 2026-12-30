// Compare all displayed mixture cells to the archived report without a browser.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-larch."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=k=>Array.from(fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
let checks=0;
for (const [tag,r] of Object.entries(report.frames))for(const mode of ["pulse","core"])for(const z of [0,3]){
 const [panel,a,b,pos]=tag.split(".");
 const f=r.arms[mode], prefix="z"+z+".";
 for(const value of [0,1,2,3])for(const gain of [0,1,2,3]){
  for(const [id,v] of Object.entries({panel,mode,base:z,phrase:a+"."+b,pos,value,gain}))fake[id].value=String(v);
  if(!checks)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
  else fake.value.change();
  const label=prefix+"m"+(value+gain*4);
  const t=report.cells.indexOf(label),origin=report.cells.indexOf(prefix+"m0");
  const loss=i=>f.grid.original.C[1][i]-f.grid.protected.C[1][i];
  assert.ok(fake.contrast.textContent.endsWith(fmt(loss(t)-loss(origin))));
  for(const [key,slot] of [["total","total"],["direct","direct.alone"],["via","attention.alone"]])assert.equal(fake[key].textContent,fmt(f.estimates[prefix+slot][1][0]));
  const table=cells("answers");
  for(const [i,edit] of ["original","protected"].entries()){
   const q=f.grid[edit];
   assert.deepEqual(table.slice(4*i+1,4*i+4),[fmt(q.C[1][t]),fmt(q.lead[1][t]),q.wins[1][t]+" / 96"]);
  }
  const expert=Array.from(fake.expert.innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
  assert.deepEqual(expert,["input","router","shared"].map(k=>fmt(f.estimates[prefix+"q3."+k][1][0])));
  assert.equal(cells("edges").length,16);
  for(const v of Object.values(fake))assert.doesNotMatch((v.textContent||"")+(v.innerHTML||""),/NaN|undefined|Infinity/);
  checks++;
 }
 for(const [id,i,j] of [["scale","0","3"],["content","3","0"],["all","3","3"],["none","0","0"]]){
  fake[id].click();assert.equal(fake.value.value,i);assert.equal(fake.gain.value,j);
 }
}
assert.equal(checks,1536);
console.log(checks,"offline states checked");
