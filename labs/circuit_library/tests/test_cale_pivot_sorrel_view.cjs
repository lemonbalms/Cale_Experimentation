// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-sorrel.");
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

  const [c,cue,panel,h]=["pair","cue","panel","host"].map(k=>node(k).value);
  const start=("BD".includes(c)?16:0)+(Number(panel)-1)*8+(cue==="last"?1:0);
  const get=f=>report.frames[(start+2*f)+"."+c].outcomes;
  const text=id=>node(id).innerHTML;
  for(const id of ["summary","cards","cells","columns","terms","routes","reader","plot","onset"]){
    assert(text(id).length);
    assert(!/NaN|undefined|Infinity/.test(text(id)),id);
  }
  assert(text("summary").includes(get(0).PT.peer+"회 → "+get(3).PT.peer+"회"));
  assert.equal(text("terms").match(/<tr>/g).length,7);
  assert.equal(text("routes").match(/<tr>/g).length,81);
  assert.equal(text("plot").match(/polyline/g).length,2);
  const cells=[...text("cells").matchAll(/<span>(\d+) \/ 96<\/span>/g)].map(m=>Number(m[1]));
  assert.equal(cells.length,16);
  for(let j=0;j<16;j++)assert.equal(cells[j],get(h)["grid"+h+Math.floor(j/4)+(j%4)].peer);
  for(const a of ["unique02","unique3"])assert(text("reader").includes(get(h)[a+".actual.PT"].peer+" / 96"));
}
visit(Object.keys(options));
assert.equal(count,64);
console.log("OK",count,"offline configurations");
