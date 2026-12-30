// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = process.argv[2] || path.resolve(__dirname, "../experiments/cale/pivot-clove.");
const html = fs.readFileSync(prefix+"html","utf8");
const report = JSON.parse(fs.readFileSync(prefix+"json","utf8"));
assert(!/https?:\/\/|__DATA__/i.test(html));
const elements = {}, options = {};
const node = id => elements[id] ||= {addEventListener(key,fn){assert.equal(key,"change");this.trigger=fn}};
for(const [,id,body] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 options[id]=[...body.matchAll(/<option [^>]*value="(\w+)"/g)].map(x=>x[1]);
 if(id==="letter") options[id]=[...body.matchAll(/<option>([A-D])<\/option>/g)].map(x=>x[1]);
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
  const [c,cue,w,g,r]=["letter","cue","word","panel","probe"].map(k=>node(k).value);
  const pair="AC".includes(c)?"AC":"BD", key=pair+g+"."+cue+"."+w;
  const a=report.frames[key], t=report.trials[key];
  const markup=k=>node(k).innerHTML;
  const fmt=x=>(x>0?"+":"")+x.toFixed(3);
  for(const k of ["cards","path","components","grid","signals","effects"]){
    assert(markup(k).length && !/undefined|Infinity|NaN/.test(markup(k)),k);
  }
  const label=r+"."+c+".live.";
  const values=[...markup("cards").matchAll(/<strong[^>]*>(.*?)<\/strong>/g)].map(x=>x[1]);
  assert.equal(values[0],fmt(t.mean[t.labels.indexOf(label+"gap")][0]));
  assert.equal(parseInt(values[1]),Math.round(96*t.mean[t.labels.indexOf(label+"strict")][0]));
  const vote=report.words[pair+"."+cue][label+"gap"];
  assert.equal(values[2]==="두 문구",Boolean(vote));
  for(const mode of ["ref","empty","rest","only","h22","offempty","offrest","offonly"]){
    const stat=a.results[mode][c+".live"];
    assert(markup("grid").includes(stat.gap.toFixed(3)+" · "+stat.strict+"/96"));
    assert(markup("signals").includes(a.paired[mode].live.pairs+"/96"));
  }
  const seq=["pre38","pre39","preMLP","live","mlp38","attn39","mlp39","routed39","shared39","gain39","viaP","resetP","P"];
  const cells=[...markup("effects").matchAll(/<td>([^<]+)<\/td>/g)].map(x=>x[1]);
  const expected=seq.flatMap(rt=>t.mean[t.labels.indexOf(r+"."+c+"."+rt+".gap")].map(fmt));
  assert.deepEqual(cells,expected);
  assert.deepEqual([...(markup("path")+markup("components")).matchAll(/<b>([^<]+)<\/b>/g)].map(x=>x[1]),expected.filter((x,i)=>i%3===0).slice(0,11));
}
visit(Object.keys(options));
assert.equal(count,512);
console.log(count,"settings verified");
