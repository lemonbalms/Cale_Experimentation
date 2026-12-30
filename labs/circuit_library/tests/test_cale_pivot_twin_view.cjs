const fs=require("node:fs"), path=require("node:path"), vm=require("node:vm");
const assert=require("node:assert/strict");
const read=name=>fs.readFileSync(path.join(__dirname,"../experiments/cale",name),"utf8");
const reports=Object.fromEntries(["cube","twin"].map(k=>[k,JSON.parse(read("pivot-"+k+".json"))]));
const html=read("pivot-twin.html"), script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes={};
for(const m of html.matchAll(/\sid="([a-z0-9]+)"/g)){
  nodes[m[1]]={value:"",setAttribute(k,v){this[k]=v;},addEventListener(k,v){this[k]=v;}};
}
nodes.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const ctx={document:{getElementById:id=>nodes[id]}};
const fmt=x=>(x>0?"+":"")+x.toFixed(3);
const bars=id=>Array.from(nodes[id].innerHTML.matchAll(/<b>([^<]*)<\/b>/g),x=>x[1]);
let checked=0, extra=0;
for(const study of ["cube","twin"])for(const panel of ["JB","JD"])
for(const verb of ["copy","report"])for(const metric of ["loss","lead","clean","cue"]){
  const key=panel+"."+verb;
  const c=reports[study].cells[key], t=reports.twin.cells[key];
  for(const [k,v] of Object.entries({study,panel,verb,metric,host:"Reply"}))nodes[k].value=v;
  if(checked===0)vm.runInNewContext(script,ctx);
  else nodes.metric.change();
  nodes.reset.click();
  let prev=0;
  for(let j=0;j<64;j++){
    const mask=j^(j>>1);
    if(j)nodes["bit"+Math.log2(prev^mask)].click();
    prev=mask;
    const value=c.summary.J[metric].values[mask];
    assert.equal(nodes.value.textContent,fmt(value));
    const wins=["clean","swap"].map(mode=>c.last.scores[String(mask).padStart(2,"0")+"."+mode].J.wins);
    assert.deepEqual(nodes.score.textContent.match(/\d+(?=\/96)/g).map(Number),wins);
    for(let i=0;i<6;i++)assert.equal(nodes["bit"+i]["aria-pressed"],String(Boolean(mask&(1<<i))));
    assert.ok(!/undefined|NaN|Infinity/.test(nodes.score.textContent+nodes.explain.textContent+nodes.sum.textContent));
    checked++;
  }
  const summary=c.summary.J[metric].summary;
  assert.deepEqual(bars("shares"),["head","even","others","odd","state","prefix"].map(k=>fmt(summary["share."+k])));
  for(const word of ["Reply","Answer"]){
    nodes.host.value=word;
    nodes.host.change();
    const refs=t.additional.tests;
    assert.deepEqual(bars("parts"),["whole","center","difference","length","direction"].map(k=>fmt(refs[word+"."+metric+"."+k+".pos"].mean)));
    extra+=5;
  }
  for(const [k,n] of [["all",63],["preset",3],["reset",0]]){
    nodes[k].click();
    assert.equal(nodes.value.textContent,fmt(c.summary.J[metric].values[n]));
  }
}
assert.equal(checked,2048);
assert.equal(extra,320);
console.log(checked,"crossed readings and",extra,"component summaries checked");
