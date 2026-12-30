const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const get = file => fs.readFileSync(path.join(__dirname, "../experiments/cale",file),"utf8");
const html = get("pivot-mixer.html");
const report = JSON.parse(get("pivot-mixer.json"));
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
nodes.cohort.value="fresh";
nodes.mode.value="insert";
nodes.value.checked=true;
vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]}});
const numeric=html=>Array.from(html.matchAll(/<td>(-?[0-9]+\.[0-9]+)<\/td>/g),m=>m[1]);
let cases=0;
for(const [name,cohort] of Object.entries(report.cohorts)){
  nodes.cohort.value=name;
  for(const [key,cell] of Object.entries(cohort.cells)){
    [nodes.panel.value,nodes.style.value,nodes.cue.value]=key.split(/[._]/);
    for(const [arm,row] of Object.entries(cell.arms)){
      [nodes.pin.value,nodes.mode.value]=arm.split(".");
      const sign=nodes.mode.value==="insert"?1:-1;
      const q=k=>row.scores[k].J;
      const effect=(end,base=0)=>(sign*(q(base).lead-q(end).lead)).toFixed(3);
      const embedded=data[name+"."+key+"."+arm];
      for(const label of Object.keys(row.scores))assert.deepEqual(embedded.scores[label],q(label));
      for(let mask=0;mask<8;mask++){
        nodes.value.checked=!!(mask&1);
        nodes.rms.checked=!!(mask&2);
        nodes.gate.checked=!!(mask&4);
        nodes.gate.change();
        assert.equal(nodes.delta.textContent,effect(mask));
        assert.equal(nodes.lead.textContent,q(mask).lead.toFixed(3));
        assert.equal(nodes.wins.textContent,q(mask).wins+"/96");
        cases++;
      }
      assert.deepEqual(numeric(nodes.scores.innerHTML),[1,2,4].flatMap(bit=>[effect(bit),effect(7,7^bit),effect(7^bit)]));
      assert.deepEqual(numeric(nodes.edits.innerHTML),["","zero","double","left","right"].flatMap(k=>[effect(k+"1",k+"0"),effect(k+"7",k+"0")]));
      for(let i=0;i<4;i++)assert.ok(nodes.streams.innerHTML.includes(">"+effect("only"+i)+"<"));
      if(cell.tests){
        const result=cell.tests[arm];
        assert.equal(nodes.verdict.textContent.startsWith("점수 경로 통과"),result.path);
        assert.equal(nodes.verdict.textContent.includes("가중치 대조 통과"),result.weight);
      }else assert.match(nodes.verdict.textContent,/첫 글자/);
    }
  }
}
assert.equal(cases,512);
console.log(cases,"factor configurations verified");
