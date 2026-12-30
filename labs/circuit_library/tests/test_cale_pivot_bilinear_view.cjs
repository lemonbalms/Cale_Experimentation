const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const get = file => fs.readFileSync(path.join(__dirname, "../experiments/cale",file),"utf8");
const html = get("pivot-bilinear.html");
const report = JSON.parse(get("pivot-bilinear.json"));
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
nodes.mix.value="15";
vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]}});
assert.deepEqual(data.verdict,report.verdict);
assert.deepEqual(data.sensitivity, JSON.parse(get("pivot-perp.json")).sensitivity);
assert.match(nodes.sensitivity.textContent,/392번/);
let count=0;
const rounded={first:0,last:0};
for(const [key,cell] of Object.entries(report.cells)){
  [nodes.panel.value,nodes.style.value,nodes.cue.value]=key.split(/[._]/);
  nodes.cue.change();
  assert.deepEqual(data.cells[key].ratio,cell.factors.J.h5.ratio);
  assert.equal(nodes.scores.innerHTML.split("<tr>").length-1,10);
  let together=0;
  for(const [i,[word,g,u,h,v,a,b]] of data.cells[key].items.entries()){
    nodes.stem.value=String(i);
    nodes.stem.change();
    assert.ok(nodes.case.textContent.includes(word.split("").join("  ")));
    for(const point of [0,15,100]){
      nodes.mix.value=String(point);
      nodes.mix.input();
      assert.ok(!/NaN|undefined|Infinity/.test(nodes.plot.innerHTML+nodes.at.textContent+nodes.scores.innerHTML));
      if(point!==15) assert.equal(nodes.at.textContent.split(" = ")[1],(point===0?g*u:a*b).toFixed(3));
    }
    if((g-h)*(a-h)<0&&(u-v)*(b-v)<0&&(a*b-g*u)*(h*v-g*u)<0)together++;
    count++;
  }
  assert.equal(together,data.cells[key].curve.together);
  rounded[nodes.cue.value]+=Number(nodes.explain.textContent.match(/(\d+)\/96/)[1]);
  nodes.next.click();assert.equal(nodes.stem.value,"0");
  nodes.prev.click();assert.equal(nodes.stem.value,"95");
}
assert.equal(count,768);
assert.deepEqual(rounded,{last:363,first:0});
console.log(count,"cases and",count*3,"curve positions verified");
