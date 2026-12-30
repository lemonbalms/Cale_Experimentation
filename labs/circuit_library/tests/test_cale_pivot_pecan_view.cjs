// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-pecan.");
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
  const [p,c,t]=["pair","cue","path"].map(k=>node(k).value);
  const pair=k=>[1,2].map(h=>report.panels[[p+h,c,k].join(".")]);
  const z=pair(t);
  assert(node("summary").innerHTML.includes((z[0].follow.actual+z[1].follow.actual)+" / 1536"));
  for(const [id,keys] of Object.entries({
    terms:["host","m1","m2","m4","m3","m5","m6","skip"],
    corners:["host","skip","write","joint"],
    routes:["core","zero","two","three","plus3","rest","full","cut"],
    reader:["host","skip","joint","m1"]
  })){
    const rows=node(id).innerHTML.split("</tr>").slice(0,-1);
    assert.equal(rows.length,keys.length);
    for(const [j,key] of keys.entries()){
      const cells=rows[j].split("<td>");
      assert.equal(cells.length,4);
      if(id==="routes"){
        for(const h of [0,1]){
          const f=pair(key)[h].follow;
          assert(cells[h+1].includes("<b>"+f.actual+"</b>"));
          assert(cells[h+1].includes("목록 "+pair(key)[h].complete_stems.actual+" / 96"));
          assert(cells[h+1].includes("대조 "+f.plus+" / "+f.minus));
        }
        for(const letter of p){
          const v=report.votes[[letter,c,key].join(".")];
          assert(cells[3].includes(letter+" ↑"+v[0][3][4]+" ↓"+v[1][3][4]));
        }
      }else{
        const k=key==="host"?key:"actual."+key;
        const sums=(which,h)=>z[0].scores[which][h]+z[1].scores[which][h];
        for(const h of ["strict","peer"]){
          if(id==="reader"){
            assert(cells[1].includes(">"+sums(k,h)+"</span>"));
            assert(cells[2].includes(">"+sums("reader.actual."+key,h)+"</span>"));
            assert(cells[3].includes("<b>"+(z[0].reader_flips[key][0]+z[1].reader_flips[key][0])+"</b>"));
          }else{
            assert(cells[1].includes(">"+z[0].scores[k][h]+"</span>"));
            assert(cells[2].includes(">"+z[1].scores[k][h]+"</span>"));
            assert(cells[3].includes(">"+sums(k,h)+"</span>"));
          }
        }
      }
    }
  }
}
visit(Object.keys(options));
assert.equal(count,8);
console.log("All",count,"settings matched the raw aggregate tables");
