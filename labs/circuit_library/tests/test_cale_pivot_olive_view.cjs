// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-olive.");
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
  node("branch").trigger();
  const [unit,c,loc,metric,branch]=["unit","letter","cue","metric","branch"].map(k=>node(k).value);
  const panel=("AC".includes(c)?"AC":"BD")+"1."+c+"."+loc;
  assert(node("ids").textContent.includes(report.selected[unit].join(" · ")));
  assert(node("rows").textContent.includes(report.selected[unit+branch].join(" · ")));
  assert(node("note").textContent.includes(metric==="win"?"%p":"로짓"));
  assert.equal((node("effects").innerHTML.match(/<tr>/g)||[]).length,5);
  assert.equal((node("sources").innerHTML.match(/<tr>/g)||[]).length,6);
  assert.equal((node("mounts").innerHTML.match(/<article/g)||[]).length,3);
  for(const mode of ["joint","sum","cut"]){
    const {scores,rows}=report.mounts[unit][mode];
    assert(node("mounts").innerHTML.includes(scores.toLocaleString("en-US")+" / "+rows.toLocaleString("en-US")));
  }
  for(const [id,k] of [["effects",unit+".open"],["sources",unit+branch+".s0"]]){
    const x=report.intervals[panel][k+"."+metric][0];
    const desired=Math.abs(x*(metric==="win"?100:1))<0.005?"0.00":(x>0?"+":"")+(x*(metric==="win"?100:1)).toFixed(2);
    assert.equal(node(id).innerHTML.match(/<b class="[^"]*">([^<]+)<\/b>/)[1],desired);
  }
  const rec=report.behavior[panel][unit+".cut"];
  assert(node("wins").textContent.includes(rec.before+" → "+rec.after));
  for(const element of Object.values(elements)){
    assert(!/undefined|NaN|Infinity/.test(JSON.stringify(element)));
  }
}
visit(Object.keys(options));
assert.equal(count,96);
console.log(count,"verified settings");
