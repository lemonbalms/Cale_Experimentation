// Recount both metrics on each selectable arm without loading a browser or any network code.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync('experiments/cale/pivot-'+f,'utf8');
const html=read("splice.html"),el={};
for(const [,id] of html.matchAll(/ id="([a-z]+)"/g)){
  assert(!el[id]);el[id]={setAttribute(k,v){this[k]=v},querySelector(){return {focus(){}}},scrollIntoView(){}};
}
el.data.textContent=html.match(/type="application\/json">(.+?)<\/script>/s)[1];
const panels=JSON.parse(el.data.textContent);
el.prompt.value='A';el.panel.value=0;el.turn.value=0;el.metric.value=1;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>el[id]}});
const signed=x=>(x>0?"+":"")+x.toFixed(3);
const click=(id,k,v)=>el[id].onclick({target:{closest:()=>({dataset:{[k]:v}})}});
let visited=0;
for(const [stage,name] of ["splice","fork","crossread"].entries()){
  const report=JSON.parse(read(name+'.json'));
  el[name].onclick();
  el.prev.onclick();assert.equal(el.jump.value,96);
  el.jump.value=97;el.jump.onchange();assert.equal(el.jump.value,96);el.next.onclick();
  for(const k of stage?["last","free"]:["clean","first","pair"]){
    click("controls","context",k);
    assert(el.controls.innerHTML.includes('data-context="'+k+'" aria-pressed="true"'));
  }
  click("matrix","item",69);assert.equal(el.jump.value,70);
  click("matrix","item",0);
  for(const j of [0,1])for(const l of "AB")for(const t of [0,1])for(const m of [1,2]){
    const g=312+stage*2+j,p=panels[g],h=report.cohorts[g];
    assert.deepEqual(p.audit,h.audit);
    assert.deepEqual(p.replicated,report.replicated);
    el.panel.value=j;el.prompt.value=l;el.turn.value=t;el.metric.value=m;el.metric.onchange();
    assert.equal(el.overlap.hidden,!stage);
    if(stage){
      const cases=h.paired[l][t].shared;
      assert.equal(el.shared.disabled,!cases.length);
      assert(el.shared.textContent.startsWith(cases.length+" / 96"));
      for(const index of cases){
        click("matrix","item",(index+95)%96);
        el.shared.onclick();
        assert.equal(el.jump.value,index+1);
        assert.equal(el.top.textContent,p.words[index][3-3*t]);
      }
      el.metric.value=m;click("matrix","item",0);
    }
    for(let n=0;n<96;n++){
      assert.equal(el.jump.value,n+1);
      assert(el.goals.textContent.endsWith(p.words[n][3*(m===1?t:1-t)]));
      assert(el.caption.textContent.startsWith(g+"번"));
      if(stage===2&&l==="A"){
        assert(el.ordering.textContent.endsWith([...p.words[n]].sort()[3*t]+"　원본 1위 "+p.trials[l][t][n][0][0]));
      }else assert.equal(el.ordering.textContent,"");
      assert.equal(el.matrix.innerHTML.split("data-item=").length,97);
      const seen=new Set();
      for(const id of ["grid","more"]){
        for(const row of el[id].innerHTML.split('<button class="gridrow" data-arm="').slice(1)){
          const k=Number(row.split('"')[0]),a=p.arms[k],v=p.trials[l][t][n][k];
          const count=h.scores[l][a][m===1?"native":"other"][t];
          assert(row.includes("<b>"+count+"</b><span>"+v[0]+"</span><span>"+signed(v[m])+"</span></button>"));
          if(n===0||n===95){
            click(id,"arm",k);
            assert.equal(el.total.textContent,count+" / 96");
            assert.equal(el.top.textContent,v[0]);assert.equal(el.gap.textContent,signed(v[m]));
            assert(!el.arm.textContent.includes("undefined"));
            assert.equal(el.matrix.innerHTML.split('class="marker '+(m===1?"original":"other")+'"').length-1,count);
            assert(el.matrix.innerHTML.includes('aria-current="true">'+(n+1)+'</button>'));
            if(!p.native[l])assert(el.note.textContent.includes("보류"));
          }
          seen.add(k);
        }
      }
      assert.equal(seen.size,32);visited+=seen.size;el.next.onclick();
    }
  }
}
assert.equal(visited,147456);
console.log("73,728 first outputs checked under both targets across all six panels");
