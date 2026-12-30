const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const get = file => fs.readFileSync(path.join(__dirname, "../experiments/cale",file),"utf8");
const html = get("pivot-crossbar.html");
const report = JSON.parse(get("pivot-crossbar.json"));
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
nodes.metric.value="lead";
vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]}});
let cases=0;
for(const [key,cell] of Object.entries(report.cells)){
  [nodes.panel.value,nodes.style.value,nodes.cue.value]=key.split(/[._]/);
  for(const [name,row] of Object.entries(cell.arms)){
    [nodes.pin.value,nodes.mode.value]=name.split(".");
    const sign=nodes.mode.value==="insert"?1:-1;
    for(const metric of ["lead","diff"]){
      nodes.metric.value=metric;
      nodes.metric.change();
      const effect=(k,a="base")=>(sign*(row.scores[a].J[metric]-row.scores[k].J[metric])).toFixed(3);
      const expected=Array.from({length:16},(_,i)=>effect(""+Math.floor(i/4)+i%4));
      const table=Array.from(nodes.grid.innerHTML.matchAll(/>([-.0-9]+)<\/td>/g),m=>m[1]);
      assert.deepEqual(table,expected);
      assert.equal(nodes.grid.innerHTML.split('class="self"').length-1,4);
      assert.ok(!/NaN|undefined|Infinity/.test(nodes.grid.innerHTML+nodes.scores.innerHTML+nodes.edits.innerHTML));
      const edits=Array.from(nodes.edits.innerHTML.matchAll(/<td>([-.0-9]+)<\/td>/g),m=>m[1]);
      assert.deepEqual(edits.filter((n,i)=>i%2===1),[effect("33"),...["zero","double","left","right"].map(k=>effect(k+"1",k+"0"))]);
      if(cell.tests){
        assert.equal(nodes.verdict.textContent.includes("모든 입력에서 위치 4 우세 통과"),cell.tests[name].reader);
        assert.equal(nodes.weight.textContent.includes("가중치 대조 통과"),cell.tests[name].weight);
      }
      cases++;
    }
  }
}
assert.equal(cases,64);
console.log(cases,"matrices and",cases*16,"cells verified");
