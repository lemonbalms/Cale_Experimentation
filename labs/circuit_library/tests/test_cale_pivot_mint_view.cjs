// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-mint.");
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
  const [c,q,w,g,r,src]=["letter","cue","host","group","route","source"].map(k=>node(k).value);
  const pair="AC".includes(c)?"AC":"BD";
  const h=pair+g+"."+q+"."+w;
  const a=report.frames[h];
  const html=k=>node(k).innerHTML;
  const fmt=x=>(x>0?"+":"")+x.toFixed(2);
  const pct=x=>(100*x).toFixed(1)+"%";
  for(const k of ["cards","explain","changes","signals","controls","peak","plot","all","across"]){
    assert(html(k).length && !/undefined|Infinity|NaN/.test(html(k)),k);
  }
  assert.deepEqual([...html("cards").matchAll(/<strong>(.*?)<\/strong>/g)].map(x=>x[1]),["ref","h5","keep"].map(k=>fmt(a.results[k][c+"."+r].gap)));
  assert.deepEqual([...html("cards").matchAll(/1위　(\d+) \/ 96/g)].map(x=>+x[1]),["ref","h5","keep"].map(k=>a.results[k][c+"."+r].strict));
  assert.equal(html("changes").match(/<tr[ >]/g).length,6);
  assert.equal(html("signals").match(/<tr[ >]/g).length,5);
  assert.equal(html("controls").match(/<tr[ >]/g).length,3);
  const bars=a.screen[src.slice(0,2)][src[2]];
  assert.equal(html("plot").match(/<div /g).length,32);
  assert.equal(html("all").match(/<tr[ >]/g).length,33);
  assert(html("peak").includes("5번 "+pct(bars[5])));
  for(const n of ["h5","matrix","near"]){
    const t=report.trials[h],j=t.labels.indexOf(n+"."+c+"."+r+".gap");
    for(const m of t.mean[j]) assert(html("controls").includes(fmt(m)));
  }
}
visit(Object.keys(options));
assert.equal(count,768);
console.log(count,"settings verified");
