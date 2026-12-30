const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-aspen."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=id=>Array.from(fake[id].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
const bold=k=>Array.from(fake[k].innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
let n=0;
for(const ending of ["A","C","A*","C*","B","D"])for(const mode of ["natural","fixed"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"])for(const metricId of [0,1,2]){
 for(const [k,v] of Object.entries({ending,mode,phrase,metricId}))fake[k].value=String(v);
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.mode.change();
 const x=ending[0],group=ending.length===2?"AC_BD":("AC".includes(x)?"AC":"BD"),j="CD".includes(x)?1:0;
 const f=Object.entries(report.frames).filter(([k])=>k.split(".")[0]===group&&(phrase==="all"||k.endsWith("."+phrase))).map(q=>q[1]);
 assert.equal(f.length,phrase==="all"?4:1);
 for(const [k,label] of [["A","A 행만"],["C","C 행만"],["joint","두 행 모두"]]){
  assert.ok(fake.retention.textContent.includes(label+" 편집하면 "+sum(f,r=>r.decoder.native[k].correct[0][j])+"회"));
 }
 const avg=fn=>fmt(sum(f,fn)/f.length);
 const letters=r=>r.movements.core[mode].letters[j];
 assert.deepEqual(bold("metric"),[avg(r=>letters(r)[0]),avg(r=>letters(r)[2]),avg(r=>letters(r)[2]-letters(r)[0])]);
 const pairs=cells("pairs");
 assert.equal(pairs.length,group==="AC_BD"?6:18);
 for(let i=0;i<pairs.length;i+=6){
    const xor=pairs[i].charCodeAt(0)-65^(x.charCodeAt(0)-65);
    const k={1:"parallel",2:"core",3:"cross"}[xor];
    const desc=r=>r.movements[k];
    const c=v=>sum(f,r=>desc(r).arms[v].C[j]);
    assert.deepEqual(pairs.slice(i+1,i+5),[0,1,2,3].map(id=>avg(r=>desc(r)[mode].letters[j][id])));
    assert.equal(pairs[i+5],mode==="natural"?c("drop")+" → "+c("base"):c("pos")+" → "+c("neg"));
 }
 for(const [id,grid] of [["streams","full"],["parts","parts"]]){
 const labels=["s0","s1","s2","s3",...(grid==="parts"?["rms","gate"]:[])];
 assert.deepEqual(bold(id),labels.map(k=>avg(r=>r.transmission[mode][grid].effects[k].value[j][metricId])));
 }
 const d=cells("decoder");assert.equal(d.length,18);
 for(const [i,key] of ["untouched","A","C","joint","plus","minus"].entries()){
 const expected=[mode,mode==="fixed"?"fixed_direct":"direct"].map(label=>avg(r=>r.decoder.effects[label].values[key][j][metricId]));
 assert.deepEqual(d.slice(3*i+1,3*i+3),expected);
 }
 for(const item of Object.values(fake))assert.doesNotMatch((item.textContent||"")+(item.innerHTML||""),/NaN|undefined|Infinity/);
 n++;
}
assert.equal(n,180);
console.log(n,"views verified");
