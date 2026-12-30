// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-mango.");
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

  const [g,c,cue,k]=["group","letter","cue","arm"].map(id=>node(id).value);
  const tag=[c,cue,g,k].join(".");
  const pair="AC".includes(c)?"AC":"BD";
  const rec=[1,2].map(n=>report.panels[pair+n+"."+tag]);
  const pct=v=>v===null?"판정 보류":(100*v).toFixed(2)+"%";
  const rows=name=>node(name).innerHTML.split("</tr>").slice(0,-1);
  for (const [id,keys] of [["rows",["native","projection","write","mix","head"]],["reverse",["14","13","11","7"]],["terms",["native","round","exact"]]]){
    const r=rows(id);
    assert.equal(r.length,keys.length);
    keys.forEach((key,i)=>{
      for (const [j,v] of rec.entries()){
        const cell=r[i].split("<td>")[j+1].split("</td>")[0];
        assert(cell.includes(pct(v.results[key].relative)));
        if(id!=="terms")assert(cell.includes(v.results[key].rms.toFixed(5)));
      }
    });
  }
  assert.equal(rows("steps").length,6);
  const votes=report.counts[tag].pos;
  assert(node("blind").textContent.includes(votes.round_vs_linear+"/8"));
  for(const [j,stage] of ["native","projection","write","mix"].entries()){
     assert(rows("rows")[j].includes(">"+votes["head_vs_"+stage]+"/8<"));
  }
  for(const v of rec)assert(node("blind").textContent.includes(v.blind_equal+"/384"));
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,2*4*2*5);
console.log(count,"verified view settings");
