// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-guava.");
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



  const [c,g,m,q,t]=["letter","group","arm","compare","target"].map(k=>node(k).value);
  const tag=[c,g,m,/^(first|last)_/.test(q)?q.replace("_","."):"cue."+q].join(".");
  const pair="AC".includes(c)?"AC":"BD";
  const votes=report.counts[tag];
  const rec=[1,2].map(j=>report.panels[pair+j+"."+tag]);
  const rows=k=>node(k).innerHTML.split("</tr>").slice(0,-1);
  const pct=x=>x===null?"보류":(100*x).toFixed(2)+"%";
  const models=["geometry","rounded","cache"];
  for(const [k,n] of Object.entries({rows:4,scale:4,models:3,terms:6}))assert.equal(rows(k).length,n);
  for(let j=0;j<4;++j){
    const cells=rows("rows")[j].split("<td>");
    const keys=["solo"+j,"omit"+j];
    for(const [idx,key] of keys.entries()){
      for(const r of rec)assert(cells[idx+1].includes(r.intervals[key][0].toFixed(5)));
    }
    const ok=["pos","neg"].some(s=>keys.every(k=>votes[s][k]===8));
    assert.equal(cells[3].includes("8/8"),ok);
    for(const [i,k] of models.entries()){
      const col=rows("scale")[j].split("<td>")[i+1];
      for(const r of rec)assert(col.includes(pct(r.inverse[j][k].relative)));
    }
  }
  for(const [j,k] of models.entries()){
    const row=rows("models")[j].split("<td>");
    for(const [n,r] of rec.entries()){
      const model=r.signals[t][k];
      assert(row[n+1].includes(pct(model.relative)));
      assert(row[n+1].includes(model.exact+"/384"));
    }
    assert.equal(row[3].includes("통과"),rec.every(r=>r.signals[t][k].pass));
  }
  for(const [j,k] of ["direct","dot","drop_dot","energy","drop_energy","dot_vs_energy"].entries()){
    const cells=rows("terms")[j].split("<td>");
    for(const [i,r] of rec.entries())assert(cells[i+1].includes(r.intervals[k][0].toFixed(5)));
    assert.equal(cells[3],votes.pos[k]+" / "+votes.neg[k]+"</td>");
  }
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,4*2*2*10*3);
console.log(count,"verified view settings");
