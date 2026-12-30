const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-maple."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=id=>Array.from(fake[id].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
const fmt=x=>x.toFixed(2).replace("-0.00","0.00").replace("-","−");
let n=0;
for(const group of ["AC","AC_BD","BD"])for(const level of ["core","36"])for(const target of ["1.5","3.0"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"]){
 for(const [k,v] of Object.entries({group,level,target,phrase}))fake[k].value=v;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.level.change();
 const rows=Object.entries(report.frames).filter(([k])=>k.split(".")[0]===group&&(phrase==="all"||k.endsWith("."+phrase))).map(x=>x[1]);
 assert.equal(rows.length,phrase==="all"?4:1);
 const count=sum(rows,r=>r.original[0][1]),avg=f=>fmt(sum(rows,f)/rows.length);
 assert.ok(fake.scope.textContent.includes(count+"회"));
 const table=cells("dose");
 assert.equal(table.length,28);
 for(const [i,k] of ["real.10.neg","real.3.neg","zero","real.3.pos","real.10.pos","base","invert"].entries()){
 const y=rows.map(r=>r.fixed[level].last[k]);
 assert.deepEqual(table.slice(4*i+1,4*i+4),[fmt(sum(y,q=>q.gap[1])/rows.length),String(sum(y,q=>q.C[1])),String(sum(y,q=>q.T[1]))]);
 }
 const parts=id=>Array.from(fake[id].innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
 assert.deepEqual(parts("components"),["sign","size","total"].map(k=>avg(r=>r.swap[level].factors.effects[k][1])));
 for(const [name,k,labels] of [["messages","messages",["carry","attention","routed","shared","gain"]],["split","base",["attention","routed","shared","gain"]]]){
 assert.deepEqual(parts(name),labels.map(q=>avg(r=>r.swap[level].paths[k].effects[q].value[1])));
 }
 assert.equal(cells("margins").length,16);
 for(let i=0;i<4;i++){
 let y=rows.map(r=>r.swap[level].margin);
 const a=y.map(x=>i<2?x.raw.all:x[target].match.all);
 assert.deepEqual(cells("margins").slice(i*4+1,4*i+4),[...["before","after"].map(k=>fmt(sum(a,r=>r[k][i%2]*r.n)/count)),String(sum(a,r=>r.lost[i%2]))]);
 }
 assert.ok(fake.support.textContent.includes(sum(rows,r=>r.swap[level].margin[target].match.supported.n)+" / "+count));
 assert.equal((fake.chart.innerHTML.match(/<circle /g)||[]).length,10);
 for(const item of Object.values(fake))assert.doesNotMatch((item.textContent||"")+(item.innerHTML||""),/NaN|undefined|Infinity/);
 n++;
}
assert.equal(n,60);
console.log(n,"views verified");
