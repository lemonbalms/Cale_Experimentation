// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-pear.");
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

  const [pair,group,cue,metric,focus]=["letter","group","cue","metric","focus"].map(k=>node(k).value);
  const fmt=x=>Math.abs(x)<.005?"0.00":(x>0?"+":"")+x.toFixed(2);
  const rows=node("rows").innerHTML.split("<tr>").slice(1), terms=node("terms").innerHTML.split("<tr>").slice(1);
  assert.equal(rows.length,10);assert.equal(terms.length,5);
  for(const c of pair){
    const tag=[c,cue,group].join(".");
    const scores=k=>["1","2"].map(j=>fmt(report.intervals[pair+j+"."+tag][k+"."+metric][0]*(metric==="win"?100:1))).join(" / ");
    ["q25","q50","q75","restore","sw_drop","sw_clip","sw_reverse","nt_drop","nt_clip","nt_reverse"].forEach((k,i)=>assert(rows[i].includes(scores(k))));
    ["value","scale","live","rms","gate"].forEach((s,i)=>{
      assert(terms[i].includes(scores("loss_"+focus+"_"+s)));
      assert(node("matrix").innerHTML.includes(scores("edit_"+focus+"_"+s)));
      assert(node("matrix").innerHTML.includes(scores(s==="live"?focus:"original_"+focus+"_"+s)));
    });
    assert(node("wins").textContent.includes(report.behavior[pair+"1."+tag][focus].after));
  }
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,2*2*2*5*3);
console.log(count,"verified view settings");
