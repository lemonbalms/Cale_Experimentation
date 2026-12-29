// Recompute every displayed choice, joint event and score from the original shards.
const fs = require("node:fs"), assert = require("node:assert/strict"), vm = require("node:vm");
const root = "experiments/cale/";
const read = (name) => JSON.parse(fs.readFileSync(root + name, "utf8"));
const html = fs.readFileSync(root + "hinge.html", "utf8");
const audit = read("hinge-audit.json");
const elements = Object.fromEntries([...html.matchAll(/ id="([A-Za-z]+)"/g)].map(m => [m[1],{}]));
const e = elements;
e.source.textContent = html.match(/<script id="source" type="application\/json">(.+?)<\/script>/s)[1];
e.mode.value = "solo"; e.group.value = "219"; e.number.value = 1;
const context = vm.createContext({document:{getElementById:name=>e[name]}});
vm.runInContext(html.match(/<script>(.+?)<\/script>/s)[1],context);
const parsed=JSON.parse(e.source.textContent);
assert.deepEqual(parsed.decision,audit.decision);
assert.equal(parsed.rows.length,192);
let scores=0;
function winner(v){
  const sorted=v.slice().sort((a,b)=>b-a);
  return sorted[0]===sorted[1]?"tie":"ABCD"[v.indexOf(sorted[0])];
}
const ids=[280394,280396,280397,280405];
for (const group of ["219","220"]) {
  e.group.value=group;
  for (const mode of ["solo","split","batch"]) {
    e.mode.value=mode;
    let count=0;
    for(let i=0;i<96;i++) {
      const n=(group==="219"?0:96)+i;
      const item=parsed.rows[n], block=i%48;
      assert.equal(item.seed,ids[Math.floor(n/48)]);
      assert.equal(item.k,block);
      assert.equal(item.group,group);
      const file="hinge-"+group+(i<48?"a":"b")+"/edit-"+(block%3)+".json";
      const raw=read(file).results[Math.floor(block/3)][mode];
      assert.deepEqual(raw.scores,item.scores[mode]);
      assert.deepEqual(raw.checks.outside24,item.outside[mode]);
      assert.deepEqual(raw.checks.prefix23,item.prefix[mode]);
      e.number.value=i+1;
      e.number.onchange();
      const cells=[...((e.mainTable.innerHTML+e.extraTable.innerHTML).matchAll(/<td class="(?:hit)?">([^<]+)<\/td>/g))].map(v=>Number(v[1]));
      const z=raw.scores, keys=["0","1","l","lu","u.block","u.keep","lv"];
      assert.deepEqual(cells,keys.concat(Object.keys(z).filter(k=>!keys.includes(k))).flatMap(k=>z[k]));
      assert(!e.extraTable.innerHTML.includes("undefined"));
      assert.equal(e.extra.hidden,mode==="batch");
      const answer=keys.slice(2,6).map(k=>winner(z[k])).join("");
      const good=answer===item.letters.slice(0,2).repeat(2);
      assert.equal(good,e.match.textContent==="네 조건 충족");
      count+=Number(good);
      scores+=cells.length;
    }
    assert.equal(count,audit.groups[group][mode].joint.all_four);
    assert.equal(e.miss.disabled,count===96);
    if(count<96){e.miss.onclick();assert.equal(e.match.textContent,"일부 조건 미충족")}
    e.number.value=100; e.number.onchange(); assert.equal(e.number.value,96);
    e.prev.onclick(); assert.equal(e.number.value,95);
    e.next.onclick(); assert.equal(e.number.value,96);
  }
}
console.log("verified 576 views,",scores,"scores");
