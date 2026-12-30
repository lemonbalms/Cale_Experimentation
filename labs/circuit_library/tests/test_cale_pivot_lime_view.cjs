// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-lime.");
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
  const [c,cue,group,metric]=["letter","cue","group","metric"].map(k=>node(k).value);
  const tag=[c,cue,group].join("."), pair="AC".includes(c)?"AC":"BD";
  const fmt=x=>Math.abs(x)<.005?"0.00":(x>0?"+":"")+x.toFixed(2);
  const scores=k=>["1","2"].map(j=>fmt(report.intervals[pair+j+"."+tag][k+"."+metric][0]*(metric==="win"?100:1))).join(" / ");

  for(const k of ["host","switch","restore"])assert(node("totals").innerHTML.includes(scores(k)));
  const cols=report.columns[pair];
  assert(node("ids").textContent.includes(group==="rest"?cols.slice(1).join(" · "):cols[+group[1]]));
  const table=node("terms").innerHTML.split("<tr>").slice(1);
  assert.equal(table.length,5);
  ["upstream","curve","cross","total","contrast"].forEach((k,i)=>{
    for(const side of ["native","switch"]){
      for(const v of scores(side+"_"+k).split(" / "))assert(table[i].includes(v+"<small>"));
    }
  });
  const rows=node("rows").innerHTML.split("<tr ").slice(1);
  assert(rows.length===9);
  const selected=rows[group==="rest"?8:+group[1]];
  assert(selected.includes("selected"));
  for(const k of ["switch_curve","native_curve","switch_cross","native_cross"])assert(selected.includes(scores(k)));
  assert(node("wins").textContent.includes(report.behavior[pair+"1."+tag].restore.after+" / 384"));
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,4*2*9*4);
console.log(count,"verified view settings");
