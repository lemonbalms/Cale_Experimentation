const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-hazel."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
let n=0;
const fmt2=x=>x.toFixed(2).replace("-0.00","0.00").replace("-","−");
for(const group of ["AC","AC_BD","BD"]) for(const level of ["core","36"]) for(const path of ["held","live"]) for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"]) for(const op of ["drop","keep","zero"]) for(const size of ["1","8","32"]){
 for(const [k,v]of Object.entries({group,level,path,phrase,op,n:size}))fake[k].value=v;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.n.change();
 const frames=Object.entries(report.frames).filter(([k])=>k.split(".")[0]===group&&(phrase==="all"||k.endsWith("."+phrase))).map(x=>x[1]);
 const list=frames.map(x=>x.results[level][path]),len=list.length;
 assert.equal(len,phrase=="all"?4:1);
 const fields=[...fake.stats.innerHTML.matchAll(/<strong>(\d+) \/ (\d+)<\/strong>/g)];
 assert.equal(fields.length,3);
 for(const [j,key] of [op==="keep"?"value":"15",op+"T"+size,op+"M"+size].entries()){
  assert.equal(+fields[j][1],sum(list,x=>x.choices.last[key].C[1]));
  assert.equal(+fields[j][2],sum(frames,x=>sum(x.last.baseline.wins,y=>y[1])));
  assert.ok(fake.caption.textContent.includes(sum(list,x=>x.choices.last[key].T[1])+"회"));
 }
 for(const [i,k] of [1,8,32].entries()){
    const entries=list.map(x=>x.channels[op+k]);
    assert.deepEqual(cells("drops").slice(i*5,i*5+5),[String(k),fmt2(sum(entries,z=>z.delta[1])/len),
       ...["matched","first"].map(key=>fmt2(sum(entries,z=>z.controls[key][1])/len)),
       sum(entries,z=>z.selective)+" / "+len]);
 }
 assert.deepEqual([...fake.bars.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(x=>x[1]),["value","gate","both"].map(k=>fmt2(sum(list,x=>x.vector.effects[k][1])/len)));
 assert.equal(fake.ids.textContent,"후보 "+report.sets["T"+size].join(", ")+"　/　대조군 "+report.sets["M"+size].join(", "));
 const changes=sum(list,x=>x.choices.last[op==="keep"?"value":op+"T"+size].T[1]);
 const recovered=sum(list,x=>x.channels[op+size].transitions.restored[1]);
 assert.ok(fake.recovery.textContent.includes(changes?changes+"건을 추적":"판단할 수 없습니다"));
 if(changes)assert.ok(fake.recovery.textContent.includes(recovered+"건이 "));
 assert.doesNotMatch(fake.stats.innerHTML,/undefined|NaN|Infinity/);
 n++;
}
assert.equal(n,540);
console.log(n,"views verified");
