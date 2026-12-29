// Verify every selectable mixture, raw score, counterexample and crossing curve.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const root="experiments/cale/";
const read=file=>JSON.parse(fs.readFileSync(root+file,"utf8"));
const html=fs.readFileSync(root+"limb.html","utf8");
const audit=read("limb-report.json"),trace=read("limb-trace.json");
const e=Object.fromEntries([...html.matchAll(/ id="([A-Za-z]+)"/g)].map(v=>[v[1],{setAttribute(k,v){this[k]=v}}]));
e.data.textContent=html.match(/<script id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
assert.deepEqual(data.verdict,audit.verdict);
assert.equal(data.rows.length,192);
e.group.value="228";e.mode.value="only";e.number.value=1;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>e[id]}});
function winner(scores){
 return [..."ABCD"].filter((_,i)=>scores[i]===Math.max(...scores)).join("·");
}
function click(element,dataset){
 element.onclick({target:{closest:()=>({dataset})}});
}
let checked=0,conditions=0,bars=0;
for(const g of ["228","229"]){
 e.group.value=g;e.group.onchange();
 const summary=audit.groups[g],curve=trace.groups[g==="228"?"limb-230a":"limb-230b"];
 assert.deepEqual(data.curves[g],curve);
 for(const mode of ["until","after","only","skip"]){
  e.mode.value=mode;e.mode.onchange();
  const counts=[...e.curve.innerHTML.matchAll(/<b>(\d+)<\/b>/g)].map(m=>Number(m[1]));
  assert.equal(counts.length,15);
  for(let layer=25;layer<=39;layer++){
   click(e.curve,{layer:String(layer)});
   const s=curve[mode+"."+layer];
   assert.equal(counts[layer-25],s.new);
   assert(e.detail.textContent.includes(layer+"층"));
   assert(e.detail.textContent.includes(s.margin.toFixed(3)));
   bars++;
  }
 }
 let hits=0;
 for(let k=0;k<96;k++){
  const r=data.rows[k+(g==="228"?0:96)];
  const source=read("limb-"+g+(k<48?"a":"b")+"/edit-"+(k%3)+".json");
  const item=source.results[Math.floor((k%48)/3)],z=item.scores;
  assert.equal(r.group,g);assert.equal(r.k,k%48);assert.equal(r.seed,source.seed);
  assert.deepEqual(r.changed,item.checks.changed);
  assert.deepEqual(z,r.scores);
  e.number.value=k+1;e.number.onchange();
  assert.equal(e.prompt.textContent,r.question);
  assert(e.residual.innerHTML.includes("표본에서 새 글자 선택 "+summary.counts.u1.new+"/96"));
  assert(e.residual.innerHTML.includes("표본에서 원래 글자 선택 "+summary.counts.t30.old+"/96"));
  for(const n of r.options)assert(e.options.innerHTML.includes(n));
  const displayed=[...e.full.innerHTML.matchAll(/<td class="(?:top)?">([^<]+)<\/td>/g)].map(m=>Number(m[1]));
  assert.deepEqual(displayed,Object.values(z).flat());
  checked+=displayed.length;
  const expected=["l","u1","plus","t30"].map(t=>winner(z[t])).join("");
  const joint=expected===[0,1,1,0].map(i=>r.letters[i]).join("");
  assert.equal(joint,e.joint.textContent.includes("네 조건을 충족"));
  hits+=Number(joint);
  for(let i=0;i<32;i++){
   click(e.grid,{mask:String(i)});
   const key="u"+i;
   assert.equal(e.outcome.textContent,"이 문항의 1위　"+winner(z[key]));
   assert(e.score.textContent.includes(" "+summary.counts[key].new+"/96"));
   assert.deepEqual([...e.bars.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(m=>Number(m[1])),z[key]);
   assert(!e.bars.innerHTML.includes("NaN"));
   conditions++;
  }
 }
 assert.equal(hits,summary.patterns.all.joint);
 assert.equal(e.miss.disabled,hits===96);
 if(hits<96){e.miss.onclick();assert(e.joint.textContent.includes("예상과 다릅니다"))}
 e.none.onclick();
 for(const letter of "RAGEH"){e[letter].onclick();assert.equal(e[letter]["aria-pressed"],"true")}
 for(const [preset,k] of Object.entries({none:0,every:31,only:1,except:30})){
  e[preset].onclick();assert(e.mix.textContent.startsWith("조합 "+k+"　"));
 }
 e.number.value=0;e.number.onchange();assert.equal(e.number.value,1);
 e.next.onclick();assert.equal(e.number.value,2);e.prev.onclick();assert.equal(e.number.value,1);
}
console.log("Verified 192 lists,",conditions,"combinations,",checked,"scores and",bars,"crossings");
