const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const get = file => fs.readFileSync(path.join(__dirname, "../experiments/cale",file),"utf8");
const html = get("pivot-prism.html");
const ref = JSON.parse(get("pivot-splithead.json"));
const data = JSON.parse(html.match(/id="data">([\s\S]*?)<\/script>/)[1]);
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = {};
for (const id of ["heads","panel","site","frame","factor","picked","flow","verdict","totals","data","extra","baseline"]) {
  nodes[id] = {addEventListener(key,fn){this[key]=fn;}};
}
nodes.data.textContent=JSON.stringify(data);
nodes.panel.value="JB";
nodes.frame.value="last";
nodes.factor.value="gate";
nodes.site.value="h5";
nodes.heads.children=Array.from({length:32},()=>({focus(){}}));
vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]}});
assert.match(nodes.picked.textContent,/^5번/);
assert.deepEqual(data.verdict,ref.verdict);
let checks=0;
for(const [key,cell] of Object.entries(ref.cells)){
  [nodes.panel.value,nodes.frame.value]=key.split(".");
  for(nodes.site.value of ["stream","h5"]){
    for(nodes.factor.value of ["gate","up","product"]){
      nodes.site.change();
      assert.equal(nodes.baseline.textContent.includes("참고용"), !cell.eligible);
      assert.equal(nodes.heads.innerHTML.split("<button ").length-1,32);
      assert.equal(nodes.totals.innerHTML.split("<tr>").length-1,12);
      const item=cell.endings.J.outcomes[nodes.site.value];
      assert.ok(nodes.totals.innerHTML.includes("선택한 교환</td><td>"+item.lead.toFixed(3)));
      for(const idx of [0,5,11,31]){
        nodes.heads.click({target:{closest:()=>({dataset:{head:idx}})}});
        assert.ok(nodes.picked.textContent.startsWith(idx+"번"));
      }
      for(const name of ["totals","heads","flow","picked","verdict"])
        assert.doesNotMatch(nodes[name].innerHTML||nodes[name].textContent,/NaN|undefined/);
      checks++;
    }
  }
}
assert.equal(checks,36);
console.log("36 views, 144 head selections verified");
