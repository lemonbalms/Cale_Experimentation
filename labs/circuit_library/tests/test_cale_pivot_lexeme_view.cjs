const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const read = name => fs.readFileSync(path.join(__dirname,"../experiments/cale",name),"utf8");
const html = read("pivot-lexeme.html");
const report = JSON.parse(read("pivot-lexeme.json"));
const phrase = JSON.parse(read("pivot-phrase.json"));
const nodes = {};
for(const x of html.matchAll(/\sid="([a-z]+)"/g)){
  nodes[x[1]]={value:"",addEventListener(key,fn){this[key]=fn;}};
}
nodes.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const context={document:{getElementById:id=>nodes[id]}};
const fmt=x=>(x>0?"+":"")+x.toFixed(3);
let n=0;
for(const panel of ["JB","JD"])for(const cue of ["first","last"])
for(const verb of ["copy","report"])for(const reply of ["Reply","Answer"])
for(const metric of ["gain","clean.lead","clean.diff","loss.lead","loss.diff"]){
  for(const [k,x] of Object.entries({panel,cue,verb,reply,metric}))nodes[k].value=x;
  if(n===0)vm.runInNewContext(script,context);
  else nodes.metric.change();
  const which=verb+"."+reply;
  const key=report.site[0]==="verb"?reply:verb;
  const cell=report.panels[panel][key].cells[which][cue];
  const expected=Object.entries(cell.means).map(([k,z])=>[fmt(z[metric]-cell.means.native[metric]),String(cell.scores[k+".clean"].J.wins)]);
  const actual=Array.from(nodes.chart.innerHTML.matchAll(/<b>([^<]+)<\/b><span>(\d+)<\/span>/g),m=>m.slice(1));
  assert.deepEqual(actual,expected);
  const other=Object.entries(report.panels[panel][key].cells).find(([name])=>name!==which)[1][cue];
  assert.equal(nodes.full.textContent,fmt(other.means.native[metric]-cell.means.native[metric]));
  assert.equal(nodes.edge.textContent,fmt(cell.means.whole[metric]-cell.means.native[metric]));
  assert.equal(nodes.one.textContent,fmt(cell.means.axis[metric]-cell.means.native[metric]));
  const [a,b]=phrase.panels[panel].cells[which][cue].gain.native;
  assert.ok(nodes.pairs.innerHTML.includes('<tr class="active"><td>'+verb+' · '+reply+'</td><td>'+a.toFixed(3)+'</td><td>'+b.toFixed(3)+'</td><td>'+fmt(a-b)+'</td>'));
  assert.ok(!/undefined|NaN|Infinity/.test(nodes.status.textContent+nodes.chart.innerHTML+nodes.control.textContent));
  n++;
}
assert.equal(n,80);
console.log(n,"settings and",n*8,"scores checked");
