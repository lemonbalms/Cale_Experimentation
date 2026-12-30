// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-peach.");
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


  const [c,g,m,q,f]=["letter","group","arm","cue","effect"].map(id=>node(id).value);
  const pair="AC".includes(c)?"AC":"BD";
  const verify=(id,terms)=>{
    const rows=node(id).innerHTML.split("</tr>").slice(0,-1);
    assert.equal(rows.length,terms.length);
    terms.forEach(([name,key],i)=>{
      const tag=[c,g,m,name].join(".");
      const r=rows[i].split("<td>");
      for(const j of [1,2]){
        const v=report.panels[pair+j+"."+tag].intervals[key][0];
        assert(r[j].includes(v.toFixed(5)));
      }
      const n=report.counts[tag];
      assert.equal(r[3], (n?n.pos[key]+" / "+n.neg[key]:"참고")+"</td>");
    });
  };
  verify("rows",["frozen","live","update","rms","gate","joint","gate_value","gate_rms","gate_joint"].map(k=>[q+".own",k]));
  verify("terms",["own","cross","opposite","foreign"].map(k=>[q+"."+k,"live"]));
  verify("cues",["natural","context_last","context_first","scalar_last","scalar_first","interaction"].map(k=>["cue."+k,f]));
  for(const n of Object.values(elements))assert(!/undefined|NaN|Infinity/.test(JSON.stringify(n)));
}
visit(Object.keys(options));
assert.equal(count,2*4*2*2*7);
console.log(count,"verified view settings");
