// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-thyme.");
const html = fs.readFileSync(prefix+"html","utf8");
const report = JSON.parse(fs.readFileSync(prefix+"json","utf8"));
assert(!/https?:\/\/|__RESULTS__/i.test(html));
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
  const [c,cue,group,h,edge,route]=["letter","cue","group","host","edge","route"].map(k=>node(k).value);
  const pair="AC".includes(c)?"AC":"BD";
  const i=(pair==="AC"?0:16)+8*(Number(group)-1)+2*Number(h)+(cue==="last"?1:0);
  const scores=report.frames[i+"."+c].outcomes;
  const z=scores["a.actual."+route];
  const html=k=>node(k).innerHTML;
  assert(html("headline").includes("→ "+z.peer+" / 96"));
  for(const name of ["headline","plot","all","changes","signals","reader","trace","scores"]){
    assert(html(name).length && !/NaN|undefined|Infinity/.test(html(name)),name);
  }
  assert(html("headline").includes("38층 어텐션 교체"));
  assert.equal(html("changes").match(/<tr>/g).length,10);
  assert.equal(html("signals").match(/<tr>/g).length,9);
  assert.equal(html("all").match(/<tr>/g).length,78);
  assert.equal(html("reader").match(/<tr>/g).length,5);
  const shares=report.traces[pair+group+"."+cue][edge];
  for(const signal of ["P","T"]){
   for(const j of [62,69,72,76,77])assert(html("trace").includes((100*shares[signal].shares[j]).toFixed(1)+"%"));
  }
}
visit(Object.keys(options));
assert.equal(count,960);
console.log(count,"settings verified");
