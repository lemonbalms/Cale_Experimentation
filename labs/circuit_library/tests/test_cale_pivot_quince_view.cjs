// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-quince.");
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
  const [p,q,b,k,g,t]=["pair","cue","band","path","group","metric"].map(id=>node(id).value);
  const effects=["restore",...["0","3","03"].flatMap(group=>["direct","gate","both","add_direct","add_gate"].map(s=>s+group))];
  const term=["direct","add_direct","gate","add_gate","both"];
  for(const id of ["routes","terms"]){
    const rows=node(id).innerHTML.split("</tr>").slice(0,-1);
    assert.equal(rows.length,5);
    for(const [i,line] of rows.entries()){
      const path=id==="routes"?["scalar","shared","write","skip","joint"][i]:k;
      const j=id==="routes"?0:effects.indexOf(term[i]+g);
      const cells=line.split("<td>");
      for(const h of [1,2]){
        const z=report.panels[[p+h,q,path,b].join(".")];
        if(!z.n){assert(cells[h].includes("자료 없음"));continue;}
        const rate=["2","3"].includes(t);
        assert(cells[h].includes((z.mean[j][0][t]*(rate?100:1)).toFixed(rate?2:4)+"</b>"));
        assert(cells[h].includes("변경 "+z.flips[j][0]+"</span>"));
        assert(cells[h].includes("대조 "+z.flips[j][1]+" / "+z.flips[j][2]));
      }
      for(const c of p){
        const [pos,neg]=report.votes[[c,q,path,b].join(".")];
        assert(cells[3].includes(c+"　+"+pos[j][t]+" / −"+neg[j][t]));
      }
    }
  }
  for(const elem of Object.values(elements))assert(!/undefined|Infinity|NaN/.test(JSON.stringify(elem)));
}
visit(Object.keys(options));
assert.equal(count,900);
console.log("checked",count,"settings");
