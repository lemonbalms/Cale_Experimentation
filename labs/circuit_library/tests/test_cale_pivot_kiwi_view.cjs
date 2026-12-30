// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-kiwi.");
const html = fs.readFileSync(prefix+"html","utf8");
const report = JSON.parse(fs.readFileSync(prefix+"json","utf8"));
assert(!/https?:\/\/|__DATA__/i.test(html));
const elements = {}, options = {};
const node = id => elements[id] ||= {addEventListener(key,fn){assert.equal(key,"change");this.trigger=fn}};
for(const [,id,body] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 options[id]=[...body.matchAll(/<option [^>]*value="(\w+)"/g)].map(x=>x[1]);
 node(id).value=options[id][0];
}
vm.runInNewContext(html.match(/<script>([\s\S]+)<\/script>/)[1],{document:{getElementById:node}},{timeout:3000});

let count=0;
function visit(keys){
  if(keys.length){
    for(const choice of options[keys[0]]){
      node(keys[0]).value=choice;
      visit(keys.slice(1));
    }
    return;
  }

  count++;
  node("letter").trigger();

  const [pair,group,cue,metric,stage]=["letter","group","cue","metric","stage"].map(k=>node(k).value);
  const fmt=x=>Math.abs(x)<.0005?"0.000":(x>0?"+":"")+x.toFixed(3);
  const rows=node("rows").innerHTML.split("<tr>").slice(1), terms=node("terms").innerHTML.split("<tr>").slice(1);
  assert.equal(rows.length,6);assert.equal(terms.length,6);
  for(const c of pair){
    const tag=[c,cue,group].join(".");
    const scores=k=>["1","2"].map(j=>fmt(report.intervals[pair+j+"."+tag][k+"_"+stage+"."+metric][0]*(metric==="win"?100:1))).join(" / ");
    ["original","raw","static","gate","local","foreign"].forEach((k,i)=>assert(rows[i].includes(scores(k))));
    ["original_vs_raw","raw_vs_static","raw_vs_gate","static_vs_local","gate_vs_local","foreign_vs_local"].forEach((s,i)=>{
      assert(terms[i].includes(scores(s)));
    });
    const forecasts=["1","2"].map(j=>fmt(report.predictions[pair+j+"."+tag].raw.frozen.estimate)).join(" / ");
    assert(node("stats").innerHTML.includes(forecasts));
  }
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,2*2*2*5*3);
console.log(count,"verified view settings");
