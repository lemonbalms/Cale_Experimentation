// Recompute the interactive decisions from the original GPU files.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const load=n=>fs.readFileSync("experiments/cale/"+n,"utf8"),read=n=>JSON.parse(load(n));
const text=load("keypath.html"),report=read("keypath-report.json"),e={};
for(const m of text.matchAll(/ id="([a-z0-9]+)"/gi))e[m[1]]={setAttribute(k,v){this[k]=v}};
e.data.textContent=text.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const d=JSON.parse(e.data.textContent);
assert.deepEqual(d.audit,report);
for(const [k,v] of Object.entries({group:"242",mode:"cut",pair:"00",bg:"pass",n:17,kind:"gain",oldn:1,condition:"l",projection:"all"}))e[k].value=v;
vm.runInNewContext(text.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>e[id]}});
assert.match(e.explain.textContent,/선택 조합 D/);
assert.equal(e.count.textContent,"78 / 96");
e.b.onclick();
assert.match(e.explain.textContent,/선택 조합 B/);
assert.equal(e.count.textContent,"89 / 96");
let scores=0,states=0,contexts=0;
const codes=["vvv","bvv","vbv","bbv","vvb","bvb","vbb","bbb"];
const cells=h=>[...h.matchAll(/<td>([^<]+)<\/td>/g)].map(m=>m[1]);
const sign=x=>x>0?"+"+x:String(x);
const dec=x=>Number(x.toFixed(3));
function first(z){return [..."ABCD"].filter((_,i)=>z[i]===Math.max(...z)).join("·")}
for(const g of ["242","243"]){
 e.group.value=g;e.group.onchange();
 const ref=report.groups[g];
 for(const m of ["pass","cut"]){
    e.mode.value=m;e.mode.onchange();
    e.bg.value=m;
    for(const q of ["00","01","10","11"]){
        e.pair.value=q;e.pair.onchange();
        const expected=[25,30,35,39].flatMap(i=>{
           const v=ref.effects[m].pairs[q].sites[i];
           return [i+"층",v.start+" → "+v.end,String(v.gained),String(v.lost),sign(v.net),sign(dec(v.margin)),sign(ref.effects[m].route[i].net)];
        });
        assert.deepEqual(cells(e.sites.innerHTML),expected);
        contexts++;
    }
    assert.deepEqual(cells(e.order.innerHTML),[27,31,35].flatMap(i=>{
      const s=ref.effects[m].keys[i];
      return [i+"층",sign(s.first.net),sign(s.last.net),sign(dec(s.average.net)),sign(dec(s.average.margin)),ref.verdict[m+".key."+i]?"통과":"미통과"];
    }));
    const target=m==="pass"?"new":"old",rows=d.panels[g];
    for(let n=0;n<96;n++){
       const batch=read("keypath-"+g+(n<48?"a":"b")+"/edit-"+(n%3)+".json");
       const z=batch.results[batch.blocks.indexOf(n%48)].scores;
       e.n.value=n+1;e.n.onchange();
       assert.deepEqual(z,rows[n].z);
       const cellsAll=cells(e.raw.innerHTML);
       for(const [j,[key,val]] of Object.entries(z).entries()){
          assert.deepEqual(cellsAll.slice(6*j,6*j+6),[key,first(val),...val.map(String)]);
          if(m==="pass")scores+=4;
       }
       for(const [i,code] of codes.entries()){
         e.tiles.onclick({target:{closest:()=>({dataset:{index:String(i)}})}});
         const tag=m+".read."+code;
         assert.equal(e.count.textContent,ref.counts[tag][target]+" / 96");
         assert.deepEqual([...e.scores.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(v=>Number(v[1])),z[tag]);
         for(const [k,id] of ["a","b","c"].entries())assert.equal(e[id]["aria-pressed"],String(code[k]==="b"));
         states++;
       }
    }
    const v=ref.effects[m].joint;
    for(const [k,n] of [["gain",v.gained],["loss",v.lost],["same",v.flat]]){
      e.kind.value=k;e.kind.onchange();
      assert.equal(e.jump.disabled,n===0);
      assert(e.cases.textContent.endsWith("해당 문항 "+n+"개"));
      if(!n)continue;
      e.jump.onclick();
      const r=rows[e.n.value-1],win=x=>first(r.z[m+".read."+x])===r.letters[m==="pass"?1:0];
      assert.equal(k,win("bbb")===win("vvv")?"same":win("bbb")?"gain":"loss");
    }
 }
}
assert.equal(scores,101376);assert.equal(states,3072);assert.equal(contexts,16);
assert.deepEqual(d.pilot,read("readmap-report.json"));
let pilotScores=0;
for(let j=0;j<96;j++){
  const batch=read("readmap-245"+(j<48?"a":"b")+"/map-"+(j%3)+".json");
  const sample=batch.rows[batch.blocks.indexOf(j%48)];
  assert.deepEqual(sample,d.cases[j]);
  e.oldn.value=j+1;
  pilotScores+=Object.values(sample).flatMap(v=>Object.values(v)).flat().length;
  for(const site of ["all","27","31","35"])for(const c of ["0","1","2","3","l","u1"]){
    e.projection.value=site;e.condition.value=c;e.condition.onchange();
    const goal=["AB","AC","AD","BC","BD","CD"][j%6][{0:0,1:1,2:1,3:0,l:0,u1:1}[c]];
    assert.equal(e.oldgoal.textContent,"목표 글자 "+goal);
    const observed=cells(e.trial.innerHTML);
    for(const [i,t] of ["clean","erase."+site,"sham1."+site,"sham2."+site,"restore"].entries()){
      const z=sample[t][c];
      assert.deepEqual(observed.slice(i*6+1,i*6+6),[first(z),...z.map(String)]);
    }
  }
}
assert.equal(pilotScores,32256);
console.log({scores,states,contexts,pilotScores});
