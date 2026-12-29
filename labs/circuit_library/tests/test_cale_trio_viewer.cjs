// Exercise the actual offline script against every archived native and edited score.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const load=name=>fs.readFileSync("experiments/cale/"+name,"utf8"), read=name=>JSON.parse(load(name));
const html=load("trio.html"),audit=read("trio-report.json"),e={};
for(const match of html.matchAll(/ id="([a-z0-9]+)"/gi))e[match[1]]={setAttribute(k,v){this[k]=v}};
e.data.textContent=html.match(/<script id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
assert.deepEqual(data.verdict,audit.verdict);
for(const [key,value] of Object.entries({sample:"237",slot:"0",number:16,way:"pass",span:"pair",kind:"strict",direction:"pass",fixed:"00"}))e[key].value=value;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>e[id]}});
assert.match(e.pattern.textContent,/35층까지 닫으면 원래 글자/);
assert.equal(e.out.textContent,"C");
e.c.onclick();assert.equal(e.out.textContent,"B");e.c.onclick();
function click(el,values){el.onclick({target:{closest:()=>({dataset:values})}})}
function winner(z){return [..."ABCD"].filter((_,i)=>z[i]===Math.max(...z)).join("·")}
function values(el){return [...el.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(m=>m[1])}
const keys=["","27","31","pair","35","left","right","triple"];
let scores=0,gates=0,switches=0,groups=0;
for(const g of ["237","238"]){
 e.sample.value=g;e.sample.onchange();
 const stats=audit.groups[g],rows=data.rows[g];
 const ref=read("trio-context.json").groups[g];
 assert.deepEqual(ref,data.context[g]);
 for(const way of ["pass","cut"])for(const pair of ["00","01","10","11"]){
   e.direction.value=way;e.fixed.value=pair;e.fixed.onchange();
   const z=ref[way].pairs[pair];
   const actual=[...e.zones.innerHTML.matchAll(/<td>([^<]+)<\/td>/g)].map(m=>m[1]);
   const expected=[25,30,35,39].flatMap(k=>{
     const m=z.sites[k];
     return [k+"층",String(m.positive),String(m.negative),(m.net>0?"+":"")+m.net,m.margin.toFixed(3),ref[way].average[k].net.toFixed(2)];
   });
   assert.deepEqual(actual,expected);
   const a=way==="pass"?z.new_before:z.new_after;
   assert(e.probe.textContent.includes("차단 "+a+"/96개"));
   const effects=[...e.at35.textContent.matchAll(/([-+]?\d+)개/g)].map(m=>Number(m[1]));
   assert.deepEqual(effects,["k","v","b"].map(k=>z.projection[k].net));
   const kv=z.projection.k_after_v,sign=way==="pass"?1:-1;
   const conditional=[...e.conditional.textContent.matchAll(/([-+]?\d+(?:\.\d+)?)[개점]/g)].map(m=>Number(m[1]));
   assert.deepEqual(conditional,[sign*kv.net||0,Number((sign*kv.margin).toFixed(3))||0]);
   groups++;
 }
 for(let s=0;s<2;s++){
  e.slot.value=s;e.slot.onchange();
  const prefix=s?"second.":"";
  let strict=0;
  for(let i=0;i<96;i++){
   const src=read("trio-"+g+(i<48?"a":"b")+"/edit-"+(i%3)+".json");
   const z=src.results[src.blocks.indexOf(i%48)].scores;
   assert.deepEqual(z,rows[i].scores);
   e.number.value=i+1;e.number.onchange();
   const all=[...e.raw.innerHTML.matchAll(/<td class="(?:top)?">([^<]+)<\/td>/g)].map(m=>+m[1]);
   assert.deepEqual(all,Object.values(z).flat());
   if(!s)scores+=all.length;
   assert(e.options.innerHTML.includes("<mark>["+rows[i].letters[s]+"] "+rows[i].options[0]+"</mark>"));
   if(e.pattern.textContent.includes("네 조건을 충족"))strict++;
   for(const other of [false,true]){
    if(e.rest["aria-pressed"]!==String(other))e.rest.onclick();
    for(let j=0;j<8;j++){
     click(e.levels,{j:String(j)});
     const tag=other?(j===7?"u1":"cut."+keys[7-j]):(j===0?"l":"pass."+keys[j]);
     const k=prefix+tag;
     assert.equal(e.out.textContent,winner(z[k]));
     assert.deepEqual(values(e.scores).map(Number),z[k]);
     for(const [idx,name] of ["a","b","c"].entries())assert.equal(e[name]["aria-pressed"],String(!!(j&(1<<idx))));
     assert.equal(e.status.textContent,"새 글자 "+stats.counts[k].new+"개  /  원래 글자 "+stats.counts[k].old+"개");
     gates++;
    }
   }
   for(const way of ["pass","cut"])for(const [span,list] of Object.entries({pair:["none","k","v","b"],triple:["none","kkk","vvv","bbb"],third:["b","bbk","bbv","bbb"]})){
    const target=way==="pass"?"new":"old";
    e.way.value=way;e.span.value=span;e.span.onchange();
    const fields=values(e.bars);
    for(const [j,op] of list.entries()){
     const k=prefix+way+".proj."+op;
     click(e.bars,{i:String(j)});
     assert.equal(fields[2*j],stats.counts[k][target]+"/96");assert.equal(fields[2*j+1],winner(z[k]));
     assert(e.detail.textContent.endsWith(z[k].map((v,l)=>"ABCD"[l]+" "+v).join("　")));
     switches++;
    }
   }
  }
  assert.equal(strict,s?stats.second.strict:stats.first.all.strict);
  for(const kind of ["strict","restored","still_new","failed"]){
   e.kind.value=kind;e.kind.onchange();
   const n=+e.rate.textContent.match(/(\d+)\/96/)[1];
   if(!s) assert.equal(n,kind==="failed"?96-strict:stats.first.all[kind]);
   assert.equal(e.jump.disabled,n===0);
   if(n){e.jump.onclick();if(kind==="restored")assert(e.pattern.textContent.includes("돌아옵니다"))}
  }
 }
}
assert.equal(scores,86016);assert.equal(gates,6144);assert.equal(switches,9216);
assert.equal(groups,16);
console.log({scores,gates,switches,groups});
