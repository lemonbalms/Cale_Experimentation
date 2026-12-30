// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-cocoa.");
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
  const models=["bf16","r2","r4","r8","fp32","fp64"];
  for(const [k,n] of Object.entries({rows:9,scale:6,models:6,terms:8,behavior:10}))assert.equal(rows(k).length,n);
  for(let j=0;j<9;++j){
    const cells=rows("rows")[j].split("<td>");
    const group=["3","0","03"][Math.floor(j/3)];
    const keys=[["solo","omit"],["dot","drop_dot"],["energy","drop_energy"]][j%3].map(k=>k+group);
    for(const [idx,key] of keys.entries()){
      for(const r of rec)assert(cells[idx+1].includes(r.intervals[key][0].toFixed(5)));
    }
    const ok=["pos","neg"].some(s=>keys.every(k=>votes[s][k]===8));
    assert.equal(cells[3].includes("8/8"),ok);
  }
  for(let j=0;j<4;++j){
    for(const [i,k] of models.entries()){
      const col=rows("scale")[i].split("<td>")[j+1];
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
  for(const [j,k] of ["pair_vs_0","pair_vs_3","pair_vs_12","joint","dot3_vs_0","dot_vs_energy3","live_drop_dot3","live_drop_dot03"].entries()){
    const cells=rows("terms")[j].split("<td>");
    for(const [i,r] of rec.entries())assert(cells[i+1].includes(r.intervals[k][0].toFixed(5)));
    assert.equal(cells[3],votes.pos[k]+" / "+votes.neg[k]+"</td>");
  }
  for(const [j,k] of ["source","fixed","dot3","no_dot3","solo03","rest03","all","live_no_dot3","live_no_dot03","live"].entries()){
    const cells=rows("behavior")[j].split("<td>");
    if(j===7 || j===8)assert(cells[0].includes("내적 제외와 게이트 갱신"));
    let change=0;
    for(const i of [1,2]){
      const own=q==="first_own"?"first":"last";
      const x=report.panels[[pair+i,c,g,m,own,"own"].join(".")].behavior[k];
      assert(cells[i].startsWith(x.correct+"/384"));
      change+=x.gained-x.lost;
    }
    assert.equal(parseInt(cells[3]),change);
  }
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,4*2*2*10*3);
console.log(count,"verified view settings");
