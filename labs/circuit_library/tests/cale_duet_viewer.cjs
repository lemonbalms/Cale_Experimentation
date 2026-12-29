// Exercise all schedules and both slots against the three independently saved shards.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const root="experiments/cale/", file=name=>fs.readFileSync(root+name,"utf8");
const read=name=>JSON.parse(file(name));
const html=file("duet.html"),audit=read("duet-report.json"),trace=read("duet-read.json");
const e=Object.fromEntries([...html.matchAll(/ id="([A-Za-z]+)"/g)].map(m=>[m[1],{setAttribute(k,v){this[k]=v}}]));
e.data.textContent=html.match(/<script id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
assert.deepEqual(data.verdict,audit.verdict);
assert.deepEqual(data.bypasses,read("duet-extra.json").groups);
for(const [key,result] of Object.entries(data.tests)){
 const matches=Object.values(audit.groups).flatMap(g=>Object.entries(g.tests).filter(([k])=>k.startsWith(key+".")));
 assert(matches.length>0);
 assert.equal(result,matches.every(([,v])=>v.pass));
}
e.group.value="232";e.slot.value="0";e.number.value=1;e.kind.value="strict";e.way.value="pass";
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>e[id]}});
function choose(el,dataset){el.onclick({target:{closest:()=>({dataset})}})}
const corners=[
  ["l","pass.27","pass.31","pass.pair"],
  ["cut.pair","cut.31","cut.27","u1"],
];
function winner(z){return [..."ABCD"].filter((_,i)=>z[i]===Math.max(...z)).join("·")}
let count=0,states=0,projections=0;
for(const g of ["232","233"]){
 e.group.value=g;e.group.onchange();
 const bypass=data.bypasses[g];
 assert(e.follow.textContent.includes(" "+bypass.n+"개"));
 const visible=[...e.drop.innerHTML.matchAll(/<td>(\d+)<\/td>/g)].map(m=>Number(m[1]));
 const names=["cut.pair",...Array.from({length:15},(_,i)=>i+25).filter(i=>i!==27&&i!==31).map(i=>"drop."+i),"drop.four"];
 assert.deepEqual(visible,names.flatMap(k=>{
  const r=bypass.changes[k];return [bypass.counts[k].new,r.still_new,r.back_to_old,r.neither];
 }));
 const summary=audit.groups[g],head=trace.groups["duet-234"+(g==="232"?"a":"b")];
 assert.deepEqual(data.projections[g],head);
 for(const way of ["pass","cut"]){
  e.way.value=way;e.way.onchange();
  const target=way==="pass"?"new":"old";
  const ns=[...e.dest.innerHTML.matchAll(/<b>(\d+)\/24<\/b>/g)].map(m=>Number(m[1]));
  assert.deepEqual(ns,["all","digits","rest","last","earlier"].map(k=>head[way+"."+k][target]));
  for(const a of "0kvb")for(const b of "0kvb"){
   const code=a+b,stats=head[way+"."+code];
   choose(e.matrix,{m:code});
   assert(e.focus.textContent.endsWith("　"+stats[target]+"/24개"));
   assert(e.margin.textContent.includes(stats.new_margin.toFixed(3)+"점"));
   assert(e.matrix.innerHTML.includes('data-m="'+code+'"'));
   projections++;
  }
 }
 for(let s=0;s<2;s++){
  e.slot.value=String(s);e.slot.onchange();
  const pre=s?"second.":"",group=summary[s?"second":"first"].all;
  let hits=0;
  for(let n=0;n<96;n++){
   const r=data.rows[g][n];
   const source=read("duet-"+g+(n<48?"a":"b")+"/edit-"+(n%3)+".json");
   const z=source.results[source.blocks.indexOf(n%48)].scores;
   assert.equal(r.seed,source.seed);assert.equal(r.k,n%48);assert.deepEqual(z,r.scores);
   e.number.value=n+1;e.number.onchange();
   assert.equal(e.question.textContent,r.question);
   assert(e.options.innerHTML.includes("<mark>["+r.letters[s]+"] "+r.options[0]+"</mark>"));
   const displayed=[...e.full.innerHTML.matchAll(/<td class="(?:top)?">([^<]+)<\/td>/g)].map(m=>Number(m[1]));
   assert.deepEqual(displayed,Object.values(z).flat());
   if(!s)count+=displayed.length;
   if(e.pattern.textContent.includes("여덟 조건 모두"))hits++;
   for(let context=0;context<2;context++){
    if(e.rest["aria-pressed"]!==String(!!context))e.rest.onclick();
    for(let j=0;j<4;j++){
     choose(e.corners,{n:String(j)});
     const key=pre+corners[context][j],v=z[key];
     assert.equal(e.p["aria-pressed"],String(!!(j&1)));
     assert.equal(e.q["aria-pressed"],String(!!(j&2)));
     assert.equal(e.outcome.textContent,"이 문항의 1위　"+winner(v));
     assert(e.caption.textContent.includes("새 글자 "+summary.counts[key].new+"개"));
     assert.deepEqual([...e.scores.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(m=>Number(m[1])),v);
     if(!s){
      const stat=summary.tests["interaction."+(context?"open":"closed")+".positive"];
      assert(e.interaction.textContent.includes(stat.mean.toFixed(2)+"점"));
     }
     states++;
    }
   }
  }
  assert.equal(hits,group.strict);
  for(const tag of ["strict","bypass","need_pair","miss"]){
   e.kind.value=tag;e.kind.onchange();
   const total=tag==="miss"?96-group.strict:group[tag];
   assert.equal(e.jump.disabled,total===0);assert(e.rate.textContent.includes(" "+total+"/96"));
   if(total){e.jump.onclick();if(tag==="strict")assert(e.pattern.textContent.includes("여덟 조건 모두"))}
  }
  e.number.value=0;e.number.onchange();assert.equal(e.number.value,1);
  e.next.onclick();assert.equal(e.number.value,2);e.prev.onclick();assert.equal(e.number.value,1);
  choose(e.corners,{n:"0"});e.p.onclick();e.q.onclick();
  assert.equal(e.p["aria-pressed"],"true");assert.equal(e.q["aria-pressed"],"true");
 }
}
console.log("Verified",count,"scores,",states,"gate displays and",projections,"projection cells");
