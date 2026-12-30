const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-willow."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
let n=0;
const fmt2=x=>x.toFixed(2).replace("-0.00","0.00").replace("-","−");

for(const group of ["AC","AC_BD","BD"])for(const level of ["core","36"])for(const path of ["held","attention","mlp","live"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"]){
 for(const [k,v] of Object.entries({group,level,path,phrase}))fake[k].value=v;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.path.change();
 const list=Object.entries(report.frames).filter(([k])=>k.split(".")[0]===group&&(phrase==="all"||k.endsWith("."+phrase))).map(x=>x[1][level]);
 const len=list.length,avg=fn=>fmt2(sum(list,fn)/len);
 assert.equal(len,phrase==="all"?4:1);
 const hits=[...fake.signs.innerHTML.matchAll(/<b>(\d+) \/ (\d+)<\/b>/g)];
 assert.equal(hits.length,3);
 for(const [j,[cue,field]] of [["responses","native_sign"],["first","native_sign"],["responses","changed_sign"]].entries()){
    assert.equal(+hits[j][1],sum(list,r=>sum(r[cue].data.original[field].correct,x=>x)));
    assert.equal(+hits[j][2],len*192);
 }
 const fields=[...fake.stats.innerHTML.matchAll(/<strong>(\d+) \/ (\d+)<\/strong>/g)];
 assert.equal(fields.length,2);
 for(const [j,k] of ["15","drop.one"].entries())assert.equal(+fields[j][1],sum(list,x=>x[path].choices.last[k].C[1]));
 for(const [i,k] of ["held","attention","mlp","live"].entries()){
    assert.deepEqual(cells("paths").slice(i*5+1,i*5+5),[
       ...["15","drop.one"].map(a=>avg(r=>r[k].choices.last[a].gap[1])),
       avg(r=>r[k].groups.one.loss[1]),String(sum(list,r=>r[k].choices.last["drop.one"].T[1]))]);
 }
 for(const [i,k] of ["one","seven"].entries()){
    assert.deepEqual(cells("groups").slice(i*4+1,i*4+4),[avg(r=>r[path].groups[k].loss[1]),avg(r=>r[path].groups[k].alone[1]),sum(list,r=>r[path].groups[k].recovery.restored[1])+" / "+sum(list,r=>r[path].choices.last["drop."+k].T[1])]);
 }
 for(const [i,k] of ["gate","up","both"].entries()){
    assert.deepEqual(cells("weights").slice(i*5+1,i*5+5),[avg(r=>r[path].weights[k].raw[1]),...["shield","plain"].map(m=>avg(r=>r[path].weights[k].adjusted[m][1])),sum(list,r=>r[path].weights[k].positive)+" / "+len]);
 }
 assert.ok(fake.scope.textContent.includes(sum(list,r=>r.margins.matched.count)+"건"));
 assert.ok(fake.interaction.textContent.includes(avg(r=>r[path].factorial.others_changed.changes.interaction[1])+"로짓"));
 assert.doesNotMatch(fake.stats.innerHTML,/undefined|NaN|Infinity/);
 n++;
}
assert.equal(n,120);
console.log(n,"views verified");
