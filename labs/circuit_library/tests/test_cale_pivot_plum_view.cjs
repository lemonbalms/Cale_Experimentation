// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-plum.");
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
  const [c,cue,group,metric]=["letter","cue","group","metric"].map(k=>node(k).value);
  const tag=[c,cue,group].join("."), pair="AC".includes(c)?"AC":"BD";
  const fmt=x=>Math.abs(x)<.005?"0.00":(x>0?"+":"")+x.toFixed(2);
  const scores=k=>["1","2"].map(j=>fmt(report.intervals[pair+j+"."+tag][k+"."+metric][0]*(metric==="win"?100:1))).join(" / ");
  for(const k of ["m15","order1","excess"])assert(node("totals").innerHTML.includes(scores(k)));
  assert(node("ids").textContent.includes(report.columns[pair][group].join(" · ")));
  assert(node("closure").textContent.includes(scores("remainder")));
  assert.equal((node("masks").innerHTML.match(/<b>/g)||[]).length,16);
  for(let i=1;i<16;i++)assert(node("masks").innerHTML.includes(scores("m"+i)));
  assert.equal((node("steps").innerHTML.match(/<tr>/g)||[]).length,11);
  assert.equal((node("profile").innerHTML.match(/<tr>/g)||[]).length,13);
  assert.equal((node("extra").innerHTML.match(/<tr>/g)||[]).length,4);
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,4*2*2*4);
console.log(count,"verified view settings");
