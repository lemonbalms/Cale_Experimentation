// Validate the offline explorer against the report and individual held-out trials.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-oak."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const data=JSON.parse(fake.data.textContent);
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=k=>Array.from(fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
const bold=k=>Array.from(fake[k].innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
let n=0;
for(const ending of ["A","C","A*","C*","B","D"])for(const mode of ["core","pulse"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"])for(const edit of data.rows.slice(1)){
 for(const [k,v] of Object.entries({ending,mode,phrase,edit}))fake[k].value=v;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.mode.change();
 const x=ending[0],group=ending.length===2?"AC_BD":("AC".includes(x)?"AC":"BD"),j="CD".includes(x)?1:0;
 const f=Object.entries(report.frames).filter(([k])=>k.split(".")[0]===group&&(phrase==="all"||k.endsWith("."+phrase))).map(q=>q[1]);
 assert.equal(f.length,phrase==="all"?4:1);
 const rows=f.map(r=>r.readings[mode][0]);
 const risk=sum(rows,r=>r.recovery.risk[j]);
 assert.deepEqual(bold("counts"),["s0","s3","pair","other","direct","live"].map(k=>sum(rows,r=>r.recovery.original[k][j])+" / "+risk));
 assert.deepEqual(bold("metric"),[sum(f,r=>r.baseline[0][edit].held[j])+"/"+sum(f,r=>r.baseline[0].original.wins[j]),...["original",edit].map(e=>fmt(sum(rows,r=>r.delta.live[e][j])/rows.length))]);
 const costs=cells("cost");
 assert.equal(costs.length,12);
 for(const [i,k] of ["native","drop","live"].entries()){
    const b=k==="native"?f.map(r=>r.baseline[0]):rows.map(r=>r.states[k]);
    assert.deepEqual(costs.slice(4*i+1,4*i+4),[sum(b,r=>r.original.wins[j])+" → "+sum(b,r=>r[edit].wins[j]),...["drift","mae"].map(label=>fmt(sum(b,r=>r[edit][label][j])/b.length))]);
 }
 const t=n%96,key=fake.trial.value.split("|")[1];
 assert.ok(key.startsWith(ending+"."+mode+".")&&(phrase==="all"||key.endsWith("."+phrase)));
 fake.trial.value=t+"|"+key;
 fake.trial.change();
 assert.equal(fake.words.textContent.replaceAll(" ",""),data.labels[ending][t]);
 assert.equal(fake.words.textContent.at(-1),x);
 const sample=cells("trace");assert.equal(sample.length,24);
 for(const [i,v] of data.points[key].grid.entries()){
    for(const pos of [1,2])assert.equal(sample[i*4+pos+1],fmt(v[0][t][pos])+" → "+fmt(v[data.rows.indexOf(edit)][t][pos]));
 }
 for(const item of Object.values(fake))assert.doesNotMatch((item.textContent||"")+(item.innerHTML||""),/NaN|undefined|Infinity/);
 n++;
}
assert.equal(n,420);
console.log(n,"views verified");
