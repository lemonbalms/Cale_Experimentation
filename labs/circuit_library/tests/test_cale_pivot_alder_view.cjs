// Exercise the two position questions, every mixture and every preplanned transition.
const fs=require("node:fs"), path=require("node:path"), vm=require("node:vm"), assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-alder."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g)){
 fake[m[1]]={value:"",addEventListener(k,f){this[k]=f},setAttribute(k,v){this[k]=v}};
}
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=k=>Array.from(fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const bold=k=>Array.from(fake[k].innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
let checks=0;
for(const [name,f] of Object.entries(report.frames))for(const k of ["core","pulse"])for(const pos of ["first","last"]){
 const [panel,a,b]=name.split(".");
 for(const [id,v] of Object.entries({panel,phrase:a+"."+b,mode:k,pos,grid:"frozen"}))fake[id].value=v;
 if(!checks)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.grid.change();
 const q=report.paths[name][k][pos];
 const rec=f.readings[k][0].recovery;
 assert.deepEqual(bold("counts"),["pair","other","live"].map(v=>String(rec.original[v][1])));
 assert.deepEqual(bold("bars"),Object.values(q.impacts[k].shapley).map(y=>fmt(y[1][0])));
 assert.deepEqual(bold("drops"),[q.impacts[k].detail.native[1][0],q.impacts[k].detail.drop[1][0],q.live.protected[1]].map(fmt));
 const t=f.contrasts[k][1].tests;
 for(const [i,v] of ["rescue","loss","loss.plus","loss.minus","raw.flip"].entries()){
  const r=t[v+".more"];
  assert.deepEqual(cells("stats").slice(i*4+1,i*4+4),[String(r.for),String(r.against),r.pass?"통과":"미통과"]);
 }
 for(const [grid,n] of [["frozen",32],["recomputed",9]]){
  fake.grid.value=grid;
  fake.grid.change();
  fake.clear.click();
  assert.equal(fake.b3.disabled,grid==="recomputed");
  let mask=0;
  for(let i=0;i<n;i++){
   const idx=i===8&&n===9?8:i^(i>>1);
   if(i===8&&n===9)fake.only.click();
   else if(i)fake["b"+Math.log2(idx^mask)].click();
   mask=idx;
   const y=cells("reading");
   for(const [j,e] of ["original","protected"].entries()){
    const z=q.states[grid][e];
    assert.deepEqual(y.slice(4*j+1,4*j+4),[fmt(z.C[1][idx]),fmt(z.lead[1][idx]),z.wins[1][idx]+" / 96"]);
   }
   checks++;
  }
  fake.all.click();
  assert.equal(fake.b1["aria-pressed"],"true");
 }
 for(const v of Object.values(fake))assert.doesNotMatch((v.textContent||"")+(v.innerHTML||""),/NaN|undefined|Infinity/);
}
assert.equal(checks,1968);
console.log(checks,"views verified");
