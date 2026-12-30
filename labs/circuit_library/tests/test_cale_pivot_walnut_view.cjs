// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-walnut.");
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
  node("pair").trigger();
  const [p,c,key]=["pair","cue","edge"].map(k=>node(k).value);
  const panels=[1,2].map(j=>report.panels[p+j+"."+c]);
  const sum=f=>panels.reduce((total,q)=>total+f(q),0);
  const n=k=>sum(q=>q.patterns[k].count);
  const [a,b]=key.split("_");
  assert(node("lead").innerHTML.includes(n(a)+" → "+n(b)+"회"));
  assert.equal(node("grid").innerHTML.split("<article").length,9);
  assert.equal(node("grid").innerHTML.split('class="focus"').length,3);
  for(const [id,length] of Object.entries({routes:2,parts:2,terms:4,reader:5})){
    const lines=node(id).innerHTML.split("</tr>").slice(0,-1);
    assert.equal(lines.length,length);
    for(const [j,line] of lines.entries()){
      const values=Array.from(line.matchAll(/<td><b>(\d+)<\/b>/g),m=>Number(m[1]));
      if(id==="routes"){
        const edge=j?b+"_"+a:key;
        const d=report.effects.indexOf(edge+".follow");
        assert.deepEqual(values,j?[n(b),n(a)]:[n(a),n(b)]);
        for(const ch of p){
          const result=report.votes[ch+"."+c];
          assert(line.includes(ch+' ↑'+result[0][d][4]+' ↓'+result[1][d][4]));
        }
        const controls=[1,2].map(t=>sum(q=>q.destinations[edge].follow[t]));
        assert(line.includes(">"+controls.join(" / ")+"</td>"));
      }
      if(id==="parts"){
        assert.deepEqual(values,(j?["PR","PRS","PRU","PTR"]:["P","PS","PU","PT"]).map(n));
      }
      if(id==="terms"){
        const k=["P","PT","PR","PTR"][j];
        assert.deepEqual(values,["different","scale","gate","either","both"].map(t=>sum(q=>q.disagreement[k][t])));
        assert.equal(values[0],values.slice(1).reduce((a,b)=>a+b,0));
      }
      if(id==="reader"){
        const k=["host","P","PT","PR","PTR"][j];
        assert.deepEqual(values,[sum(q=>q.scores[j?k+".skip":"host"].peer),sum(q=>q.scores["reader.actual."+k].peer),sum(q=>q.reader_flips[k][0])]);
      }
    }
  }
}
visit(Object.keys(options));
assert.equal(count,48);
console.log("Verified",count,"conditional comparisons");
