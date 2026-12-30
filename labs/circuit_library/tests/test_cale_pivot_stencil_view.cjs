const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=name=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-"+name),"utf8");
const html=read("stencil.html");
const choices=JSON.parse(read("weave-choices.json")).frames;
const [a,b,c,d]=["stencil","kernel","weave","parcel"].map(tag=>JSON.parse(read(tag+".json")));
const fake={};
for(const m of html.matchAll(/\sid="([a-z]+)"/g)){
 fake[m[1]]={value:"",addEventListener(k,f){this[k]=f;},querySelectorAll(){return Array.from({length:4},()=>({focus(){}}));}};
}
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]+?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const fmt=x=>(x>0?"+":"")+x.toFixed(3);
const cells=name=>[...fake[name].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const wins=(data,key,k)=>data.frames[key.slice(0,-1)+"last"].scores[k][key.at(-1)].wins;
let runs=0;
for(const key of Object.keys(a.cells)){
 const [panel,verb,word,letter]=key.split(".");
 const ck=key.slice(0,-2),fixture=c.cells[ck];
 for(const metric of ["loss","cue"])for(const slot of [61,63]){
  for(const [k,v] of Object.entries({target:panel+"."+letter,verb,word,metric,slot:String(slot)}))fake[k].value=v;
  if(!runs)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
  else fake.slot.change();
  assert.ok(fake.summary.textContent.startsWith(letter+"로"));
  const vals=a.cells[key].means[metric],kernel=b.cells[key],metric2=metric==="cue"?"cue":"last";
  const s=cells("stages");
  assert.equal(s.length,48);
  let order=0;
  for (const side of ["pre","post"])for (const k of ["58","60","61","63","pair","tail"]){
   const label=side+"."+k;
   assert.deepEqual(s.slice(order+1,order+3),[fmt(vals[label+".only"]),fmt(vals[label+".omit"])]);
   order+=4;
  }
  const taps=cells("taps"),sources=cells("sources");
  for (const [i,k] of ["heads","residual","gain","prefix"].entries()){
   const n=slot+"."+(1<<i);
   assert.deepEqual(taps.slice(5*i,5*i+4),[String(slot-3+i),fmt(kernel.means[metric][n]),fmt(kernel.means[metric][slot+".15"]-kernel.means[metric][slot+"."+(15^(1<<i))]),fmt(kernel.tests[metric+"."+n+".phi"].mean)]);
   const x=fixture.tests;
   assert.deepEqual(sources.slice(5*i+1,5*i+4),["raw."+k+".single","raw."+k+".phi","precise."+k+".phi"].map(t=>fmt(x[metric2+"."+t].mean)));
  }
  for(const [table,report,arms] of [
   ["scalar",b,["native.clean","all","pair.only","axis","rest"]],
   ["parcel",d,["native.clean","native.swap","all","tail.only","gate","combined","other","axis","rest"]]
  ]){
   const t=cells(table);assert.equal(t.length,arms.length*3);
   arms.forEach((k,i)=>assert.deepEqual(t.slice(3*i+1,3*i+3),[fmt(report.cells[key].means[metric][k]),String(wins(report,key,k))]));
  }
  for(let i=0;i<16;i++){
   vm.runInContext("mask="+i+";ctx="+i+";render()",context);
   const arm=i?slot+"."+i:"native.clean",gap=fixture.means.raw[metric2];
   assert.ok(fake.effect.innerHTML.includes("<strong>"+fmt(kernel.means[metric][arm])+"</strong>"));
   assert.ok(fake.effect.innerHTML.includes("정답 "+wins(b,key,arm)+" / 96"));
   const residual=i<8?gap[i]:-gap[15-i];
   assert.ok(fake.gap.innerHTML.includes("선택 후 "+fmt(residual)+"</strong>"));
   assert.equal(fake.mode.textContent.includes("뒤집어"),i>=8);
   const table=cells("choices");
   assert.equal(table.length,25);
   for(const [j,k] of ["0","2","residual_plus","residual_minus",String(i)].entries()){
    const v=choices[ck+".last"][k];
    assert.deepEqual(table.slice(j*5+1,j*5+5),[v.correct,v.donor,v.other+v.tie,choices[ck+".first"][k].correct].map(String));
   }
   assert.equal((fake.path.innerHTML.match(/<path /g)||[]).length,4);
   assert.ok(!Object.values(fake).some(el=>/undefined|NaN|Infinity/.test(el.innerHTML||"")));
   runs++;
  }
 }}
for(const which of ["inputs","contexts"]){
 fake[which].click({target:{closest:()=>({dataset:{i:1}})}});
 assert.equal(vm.runInContext(which==="inputs"?"mask":"ctx",context),13);
}
assert.equal(runs,1536);console.log(runs,"subset and background combinations verified");
