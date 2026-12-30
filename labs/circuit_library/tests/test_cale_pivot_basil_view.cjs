// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-basil.");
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
  const [c,cue,group,h,contrast,route]=["letter","cue","group","host","contrast","route"].map(k=>node(k).value);
  const i=("AC".includes(c)?0:16)+8*(Number(group)-1)+2*Number(h)+(cue==="last"?1:0);
  const frame=report.frames[i+"."+c],scores=frame.outcomes;
  const html=k=>node(k).innerHTML;
  for(const id of ["direction","cards","meaning","threshold","caption","changes","signals","geometry","reader"]){
    assert(html(id).length && !/NaN|undefined|Infinity/.test(html(id)),id);
  }
  const [a,b]=contrast==="via"?["early","cut"]:["all","am"];
  const first=scores[b+".actual."+route],second=scores[a+".actual."+route];
  const fmt=x=>(x>0?"+":"")+x.toFixed(2);
  const flag=x=>x>0?"증가":x<0?"감소":"미확인";
  const verdict=metric=>report.paired[c+"."+cue][contrast+"."+route+"."+metric]*(h==="3"?-1:1);
  const j=report.checks[i].effects.indexOf(contrast+"."+route+".gap");
  // The paired mean is exact at half-cent ties where subtracting two averages can drift.
  const delta=frame.mean[j][0];
  assert(Math.abs((second.gap-first.gap)-delta)<1e-12);
  assert.deepEqual([...html("cards").matchAll(/<strong>(.*?)<\/strong>/g)].map(x=>x[1]),[first.gap,second.gap,delta].map(fmt));
  assert.deepEqual([...html("cards").matchAll(/1위　(\d+) \/ 96/g)].map(x=>Number(x[1])),[first.peer,second.peer]);
  assert(html("cards").includes("점수 차이 "+flag(verdict("gap"))+"　·　짝 1위 "+flag(verdict("peer"))));
  assert.equal(html("changes").match(/<tr[ >]/g).length,10);
  assert.equal(html("changes").match(/class="active"/g).length,2);
  assert.equal(html("signals").match(/<tr[ >]/g).length,9);
  assert.equal(html("geometry").match(/<tr>/g).length,2);
  assert.equal(html("reader").match(/<tr>/g).length,4);
  for(const x of [frame.mean[j][1],frame.mean[j][2],...frame.intervals.map(lo=>lo[j])]){
    assert(html("threshold").includes(fmt(x)));
  }
}
visit(Object.keys(options));
assert.equal(count,320);
console.log(count,"settings verified");
