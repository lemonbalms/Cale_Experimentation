const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-"+k),"utf8");
const html=read("arrow.html"),a=JSON.parse(read("arrow.json")),b=JSON.parse(read("inlet.json"));
const gap=JSON.parse(read("context-gap.json"));
const deposit=JSON.parse(read("deposit.json"));
const e={};
for(const m of html.matchAll(/\sid="([a-z]+)"/g))e[m[1]]={value:"",addEventListener(k,f){this[k]=f;}};
e.data.textContent=html.match(/id="data" type="application\/json">([\s\S]+?)<\/script>/)[1];
const format=x=>(x>0?"+":"")+x.toFixed(3);
const ctx={document:{getElementById:k=>e[k]}};
let runs=0;
for(const [k,cell] of Object.entries(a.cells)){
 const [panel,verb,word,letter]=k.split(".");
 for(const metric of ["loss","cue","lead"]){
 for(const [id,value] of Object.entries({target:panel+"."+letter,verb,word,metric}))e[id].value=value;
 if(!runs)vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
 else e.target.change();
 for(const id of ["path","split"]){
 const actual=[...e[id].innerHTML.matchAll(/<span>([+−.0-9-]+)<\/span><span>(\d+)<\/span>/g)].map(m=>[m[1],Number(m[2])]);
 const expected=[];
 for(const i of [0,1]){
 const d=id==="path"||i?b:a;
 const arms=id==="path"?["move","axis","rest","turn_plus","turn_minus"].map(tag=>["core","gate"][i]+"."+tag):["native.clean","native.swap","axis","rest","plus","minus"];
 const frame=d.frames[k.slice(0,-1)+"last"];
 for(const n of arms)expected.push([format(d.cells[k].means[metric][n]),frame.scores[n][letter].wins]);
 }
 assert.deepEqual(actual,expected);
 }
 assert.ok(e.explain.textContent.startsWith(letter+"로"));
 const reader=[...e.reader.innerHTML.matchAll(/<tr><td>[^<]+<\/td><td>([^<]+)/g)].map(m=>m[1]);
 assert.deepEqual(reader,[cell,b.cells[k]].flatMap(z=>["first","last"].map(q=>format(z.tests[q+".response"].mean))));
 assert.ok(!/undefined|NaN|Infinity/.test(e.reader.innerHTML+e.energy.innerHTML+e.path.innerHTML+e.split.innerHTML));
 const d=deposit.cells[k];
 const rows=[...e.sites.innerHTML.matchAll(/<tr><td>(\d+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><td>(\d+)<\/td>/g)].map(m=>m.slice(1));
 assert.deepEqual(rows,Array.from({length:9},(_,i)=>String(i+55)).map(n=>[n,format(d.means[metric][n+".single"]),format(d.means[metric]["4"]-d.means[metric][n+".omit"]),String(deposit.frames[k.slice(0,-1)+"last"].scores[n+".single"][letter].wins)]));
 const parts=[...e.shapley.innerHTML.matchAll(/<td>([+0-9.-]+)<\/td>/g)].map(m=>Number(m[1]));
 assert.equal(parts.length,4);
 assert.ok(Math.abs(parts[3]-parts[2]-parts[1]-parts[0])<.0021);
 const changes=[0,0,0],loss=d.means[metric];
 for(const order of [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]]){
 let mask=0;
 for(const i of order){
 const prior=mask?loss[mask]:0;
 mask|=1<<i;
 changes[i]+=(loss[mask]-prior)/6;
 }
 }
 for(const [i,x] of [...changes,loss[7]].entries())assert.ok(Math.abs(parts[i]-x)<.000501);
 assert.ok(e.scan.textContent.includes(format(loss[4])+" 로짓"));
 if(metric!=="lead")for(const [i,g] of ["Q","K","V"].entries())assert.ok(Math.abs(parts[i]-d.tests[metric+"."+g].mean)<.000501);
 const row=gap.held_out[k.slice(0,-2)];
 assert.ok(e.paired.innerHTML.includes("<td>"+format(row.first.mean)+"</td><td>"+format(row.last.mean)+"</td><td>"+row.last.positive+" / 96</td>"));
 assert.equal(e.pairtest.textContent.includes("통과했습니다"),row.pass);
 runs++;
 }}
assert.equal(runs,72);
console.log(runs,"views",runs*22,"score-count checks",runs*9,"position checks",runs*4,"directional probes");
