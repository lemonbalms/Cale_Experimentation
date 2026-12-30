const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-flint."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={setAttribute(k,v){this[k]=v},addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
let n=0;
for(const pair of ["BD","JE","AC"])for(const path of ["live","held"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"])for(const dose of ["1","2"])for(const scope of ["own","joint"]){
 for(const [key,value]of Object.entries({pair,path,phrase,dose,scope}))fake[key].value=value;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.scope.change();
 const keys=Object.keys(report.cells).filter(k=>k.startsWith(pair+".")&&(phrase==="all"||k.startsWith(pair+"."+phrase+".")));
 assert.equal(keys.length,phrase==="all"?8:2);
 const total=keys.length*96;
 const bars=[...fake.bars.innerHTML.matchAll(/<b>(\d+) \/ (\d+)<\/b>/g)].map(m=>[+m[1],+m[2]]);
 assert.equal(bars.length,6);
 const score=(k,arm)=>report.frames[k.slice(0,-2)].last.scores[arm][pair.indexOf(k.at(-1))];
 const moved=sum(keys,k=>score(k,path==="live"?"core":"core.7").T);
 const baseline=sum(keys,k=>score(k,"native.clean").C);
 assert.ok(fake.lead.innerHTML.includes("원래 정답 "+baseline+"회")&&fake.lead.innerHTML.includes(moved+"회 전환"));
 for(const [i,m] of ["mean","ridge","tight"].entries()){
  const items=keys.map(k=>report.cells[k].edits[m+"."+dose]);
  const stats=fn=>sum(items,z=>fn(z[scope].paths[path]));
  assert.deepEqual(bars[2*i],[stats(a=>a.restored),moved]);
  assert.deepEqual(bars[2*i+1],[sum(items,z=>z[scope].stable),total]);
  assert.deepEqual(cells("keep").slice(i*4+1,i*4+4),[""+sum(items,z=>z[scope].kept),""+sum(items,z=>z[scope].first_kept),stats(a=>a.strong)+" / "+keys.length]);
  const change=(key,j=0)=>String(sum(items,z=>z.interference.changes[key][j]));
  assert.deepEqual(cells("cross").slice(i*6+1,i*6+6),[change("last.clean"),change("last."+path),change("first.clean"),change("first."+path),change("last."+path,1)]);
  const t=j=>stats(a=>a.T[j]);
  assert.deepEqual(cells("controls").slice(i*4+1,i*4+4),[(sum(items,z=>z[scope].drift)/keys.length).toFixed(3),String(t(0)),t(1)+" / "+t(2)]);
 }
 assert.ok(!Object.values(fake).some(e=>/NaN|undefined|Infinity/.test(e.innerHTML||"")));
 n++;
}
assert.equal(n,120);
console.log(n,"matched settings");
