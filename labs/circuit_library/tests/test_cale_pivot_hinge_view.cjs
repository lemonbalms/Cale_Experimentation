const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-"+k),"utf8");
const a=JSON.parse(read("ruler.json")),b=JSON.parse(read("hinge.json")),html=read("hinge.html");
const nodes={};
for(const m of html.matchAll(/\sid="([a-z0-9]+)"/g))nodes[m[1]]={value:"",addEventListener(k,v){this[k]=v;}};
nodes.data.textContent=html.match(/id="data" type="application\/json">([\s\S]+?)<\/script>/)[1];
const ctx={document:{getElementById:k=>nodes[k]}};
nodes.run.value="lattice";
nodes.testcase.value="BD.B";
const fmt=x=>(x>0?"+":"")+x.toFixed(3);
let n=0;
for(const panel of ["JB","JD"])for(const verb of ["copy","report"])for(const word of ["Reply","Answer"])for(const metric of ["loss","cue","lead","diff","clean"])for(const scope of ["full","last"])for(const subject of ["target","other","A","C"]){
 for(const [k,v] of Object.entries({panel,verb,word,metric,scope,subject}))nodes[k].value=v;
 if(n===0)vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
 else nodes.metric.change();
 const first=a.cells[[panel,verb,word].join(".")];
 const y=first.values["J."+metric];
 const pts=[...nodes.line.innerHTML.matchAll(/<g .*?<text [^>]*>([^<]*)<\/text>/g)].map(g=>g[1]);
 assert.deepEqual(pts,["zero","half","low","native","high","large"].map(k=>y[k].toFixed(2)));
 const letter=subject==="target"?"J":subject==="other"?panel[1]:subject;
 const frame=[["A","C"].includes(letter)?"AC":panel,verb,word].join(".");
 const cell=b.cells[frame+"."+letter];
 const wins=b.frames[frame+".last"].scores;
 const rows=[...nodes.rows.innerHTML.matchAll(/<tr><td>[^<]*<\/td><td>([^<]*)<\/td><td>([^<]*)<\/td><\/tr>/g)].map(m=>[m[1],Number(m[2])]);
 assert.deepEqual(rows,["native","remove","only","all","plus","minus"].map(k=>[fmt(cell.means[metric][scope][k]),wins[scope+"."+k+".clean"][letter].wins]));
 assert.ok(!/NaN|undefined|Infinity/.test(nodes.plane.innerHTML+nodes.check.textContent+nodes.line.innerHTML));
 assert.equal(nodes.check.textContent.includes("차단 검정 통과"),cell.verdict[scope].effect);
 assert.equal(nodes.curve.textContent.endsWith("검정은 통과했습니다."),first.verdict.gradient);
 n++;
}
assert.equal(n,320);
assert.match(nodes.plane.innerHTML,/예측 B–D/);
const axes=a.axes;
const dot=axes.JB.reduce((sum,x,i)=>sum+x*axes.JD[i],0);
const [x,y]=nodes.plane.innerHTML.match(/M227 138L([.0-9]+) ([.0-9]+)/).slice(1).map(Number);
assert.ok(Math.abs(x-227-122*(dot-1))<1e-8 && Math.abs(y-138+122*Math.sqrt(1-dot**2))<1e-8);
let choices=0;
for(const run of ["lattice","chord"]){
nodes.run.value=run;
const d=JSON.parse(read(run+".json"));
for(const [k,t] of Object.entries(d.cells)){
 const [pair,verb,word,letter]=k.split(".");
 for(const scope of ["full","last"])for(const metric of ["loss","cue","lead","diff","clean"]){
  for(const [name,v] of Object.entries({testcase:pair+"."+letter,verb,word,scope,metric}))nodes[name].value=v;
  nodes.testcase.change();
  const rows=[...nodes.predicted.innerHTML.matchAll(/<tr><td>[^<]*<\/td><td>([^<]*)<\/td><td>([^<]*)<\/td><\/tr>/g)].map(m=>[m[1],Number(m[2])]);
  const ref=d.frames[[pair,verb,word,"last"].join(".")].scores;
  assert.deepEqual(rows,["native","remove","only","all","plus","minus"].map(q=>[fmt(t.means[metric][scope][q]),ref[scope+"."+q+".clean"][letter].wins]));
  assert.equal(nodes.chord.textContent.includes("차단 검정 통과"), t.verdict[scope].effect);
  assert.equal(nodes.chord.textContent.includes("보류"),!t.valid);
  assert.equal(nodes.chord.textContent.includes("J·E와 A·C보다 큰 감소 확인"),!!t.verdict[scope].specific);
  assert.equal(nodes.chord.textContent.includes("교환 전 두 글자의 점수 차이 감소 확인"),pair==="BD" && t.verdict[scope].clean);
  assert.ok(!/undefined|NaN/.test(nodes.chorddose.textContent+nodes.dose.textContent));
  choices++;
 }
}
}
assert.equal(choices,480);
console.log(choices,"novel-pair views verified");
console.log(n,"views,",n*6,"curve values and",n*6,"score/count pairs verified");
