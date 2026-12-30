const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const get = file => fs.readFileSync(path.join(__dirname, "../experiments/cale",file),"utf8");
const html = get("pivot-bypass.html");
const survey = JSON.parse(get("pivot-bypass.json"));
const report = JSON.parse(get("pivot-detour.json"));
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
vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]}});
assert.deepEqual(data.verdict,report.verdict.site);
let count = 0;
for(const [k,cell] of Object.entries(report.cells)){
  [nodes.panel.value,nodes.style.value,nodes.cue.value]=k.split(/[._]/);
  for(const pin of ["0","1"]){
    nodes.pin.value=pin;
    nodes.pin.change();
    const outcome=key=>cell.endings.J.outcomes[pin+".head."+key];
    const clean=outcome("clean").lead, changed=outcome("changed").lead;
    assert.equal(nodes.joint.textContent,(clean-changed).toFixed(3));
    assert.equal(nodes.single.textContent,(clean-outcome("insert.0").lead).toFixed(3));
    assert.equal(nodes.repair.textContent,(outcome("restore.0").lead-changed).toFixed(3));
    const values=Array.from(nodes.bars.innerHTML.matchAll(/<span>([-.0-9]+)<\/span>/g),m=>m[1]);
    const expected=[];
    for(let i=0;i<4;i++){
      const a=clean-outcome("insert."+i).lead;
      const b=outcome("restore."+i).lead-changed;
      for(const x of [a,b]){
        assert.ok(x>=-0.36 && x<=1.64);
        expected.push(x.toFixed(3));
      }
    }
    assert.deepEqual(values,expected);
    assert.deepEqual(data.cells[k].survey[pin],survey.cells[k].J[pin].full.lead);
    const wins=Array.from(nodes.scores.innerHTML.matchAll(/>(\d+)\/96</g),m=>Number(m[1]));
    assert.deepEqual(wins,["clean","insert.0","changed","restore.0"].map(x=>outcome(x).wins));
    assert.ok(!/NaN|undefined|Infinity/.test(nodes.survey.innerHTML+nodes.scores.innerHTML));
    if(k.endsWith("_last")){
      assert.match(nodes.wins.textContent,/통과하지 못했습니다/);
      const result=cell.strict[pin+".site.restore"];
      if(result.original_lost) assert.ok(nodes.wins.textContent.includes(result.returned+"개를 복원"));
      else assert.match(nodes.wins.textContent,/잃은 단독 정답이 없어/);
    }else assert.match(nodes.wins.textContent,/별도로 하지 않았습니다/);
    count++;
  }
}
assert.equal(count,16);
console.log(count,"conditions and",count*8,"bar values checked");
