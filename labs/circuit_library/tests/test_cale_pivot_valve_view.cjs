const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const get = file => fs.readFileSync(path.join(__dirname, "../experiments/cale",file),"utf8");
const html = get("pivot-valve.html");
const report = JSON.parse(get("pivot-valve.json"));
const polar = JSON.parse(get("pivot-polar.json"));
const data = JSON.parse(html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = {};
for (const m of html.matchAll(/\sid="([a-z]+)"/g)) {
  nodes[m[1]] = {value:"",addEventListener(key,fn){this[key]=fn;}};
}
nodes.data.textContent=JSON.stringify(data);
nodes.panel.value="JB";
nodes.cue.value="last";
nodes.style.value="copy";
nodes.pin.value="0";
nodes.mode.value="insert";
nodes.slot.value="4";
nodes.edit.value="native";
nodes.metric.value="lead";
vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]}});
let total=0;
for(const [key,cell] of Object.entries(report.cells)){
  [nodes.panel.value,nodes.style.value,nodes.cue.value]=key.split(/[._]/);
  for(const [name,row] of Object.entries(cell.arms)){
    [nodes.pin.value,nodes.mode.value]=name.split(".");
    const sign=nodes.mode.value==="insert"?1:-1;
    const p=polar.cells[key].arms[name].scores;
    for(const metric of ["lead","diff"]){
      nodes.metric.value=metric;
      const measure=(obj,x,y="base")=>(sign*(obj[y].J[metric]-obj[x].J[metric])).toFixed(3);
      for(const slot of [1,4]){
        nodes.slot.value=String(slot);
        for(let mask=0;mask<8;mask++){
          nodes.rms.checked=!!(mask&1);
          nodes.scale.checked=!!(mask&2);
          nodes.gate.checked=!!(mask&4);
          nodes.rms.change();
          const pick=i=>mask===(slot===4?7:0)?(i?slot+"."+i+i:"base"):slot+"."+mask+"."+i;
          assert.equal(nodes.origin.textContent,p[pick(0)].J[metric].toFixed(3));
          assert.equal(nodes.two.textContent,measure(p,pick(2),pick(0)));
          assert.equal(nodes.four.textContent,measure(p,pick(4),pick(0)));
          total++;
        }
        const matrix=Array.from(nodes.matrix.innerHTML.matchAll(/>([-.0-9]+)<\/td>/g),m=>m[1]);
        assert.deepEqual(matrix,["22","24","42","44"].map(tag=>measure(p,slot+"."+tag)));
        for(const edit of ["native","swap","equal","plus","minus"]){
          nodes.edit.value=edit;
          nodes.edit.change();
          const v=row.scores;
          const values=Array.from(nodes.details.innerHTML.matchAll(/>([-.0-9]+)<\/td>/g),m=>m[1]);
          assert.deepEqual(values.slice(-2),[2,4].map(i=>measure(v,edit+"."+i+slot)));
          assert.ok(nodes.direct.innerHTML.includes(">"+measure(v,edit+".1",edit+".0")+"<"));
          assert.ok(!/NaN|undefined|Infinity/.test(nodes.chart.innerHTML+nodes.details.innerHTML+nodes.chosen.textContent));
        }
      }
    }
  }
}
assert.equal(total,1024);
console.log(total,"reader settings and 640 injection choices checked");
