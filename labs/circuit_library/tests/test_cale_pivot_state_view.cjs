// Recount both metrics on each selectable arm without loading a browser or any network code.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync('experiments/cale/pivot-'+f,'utf8');
const html=read("state.html"),el={};
for(const [,id] of html.matchAll(/ id="([a-z]+)"/g)){
  assert(!el[id]);el[id]={setAttribute(k,v){this[k]=v},querySelector(){return {focus(){}}},scrollIntoView(){}};
}
el.data.textContent=html.match(/type="application\/json">(.+?)<\/script>/s)[1];
const panels=JSON.parse(el.data.textContent);
el.prompt.value='A';el.panel.value=0;el.turn.value=1;el.metric.value=2;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>el[id]}});
const signed=x=>(x>0?"+":"")+x.toFixed(3);
const click=(id,k,v)=>el[id].onclick({target:{closest:()=>({dataset:{[k]:v}})}});
let visited=0;
for(const [idx,name] of ["state","norm"].entries()){
  const report=JSON.parse(read(name+'.json'));
  el[name].onclick();
  el.prev.onclick();assert.equal(el.jump.value,96);
  el.jump.value=97;el.jump.onchange();assert.equal(el.jump.value,96);el.next.onclick();
  assert.equal(el.mechanism.hidden,idx===0);
  if(!idx)for(const [i,code] of [[0,"010"],[2,"011"],[1,"001"],[2,"000"]]){
    click("switches","bit",i);assert(el.arm.textContent.endsWith(code));
  }
  for(const j of [0,1])for(const l of "AB")for(const t of [0,1])for(const m of [1,2]){
    const g=306+idx*2+j,p=panels[g],h=report.cohorts[g];
    assert.deepEqual(p.audit,h.audit);
    assert.deepEqual(p.replicated,report.replicated);
    el.panel.value=j;el.prompt.value=l;el.turn.value=t;el.metric.value=m;el.metric.onchange();
    assert.equal(!el.source.textContent,h.gate[l].pass);
    for(let n=0;n<96;n++){
      assert.equal(el.jump.value,n+1);
      assert.equal(el.goal.textContent,p.words[n][3*(m===1?t:1-t)]);
      const seen=new Set();
      for(const side of ["left","right"]){
        el[side].onclick();
        for(const id of ["grid","more"]){
          for(const row of el[id].innerHTML.split('<button class="row" data-arm="').slice(1)){
            const k=Number(row.split('"')[0]),a=p.arms[k],v=p.trials[l][t][n][k];
            const count=h.scores[l][a][m===1?"native":"other"][t];
            assert(row.includes("<b>"+count+"</b>"));
            assert(row.includes("</span><span>"+v[0]+"</span><span>"+signed(v[m])+"</span></button>"));
            if(n===0||n===95){
              click(id,"arm",k);
              assert.equal(el.total.textContent,count+" / 96");assert.equal(el.top.textContent,v[0]);
              assert.equal(el.gap.textContent,signed(v[m]));
              if(idx&&id==="grid"&&a.includes(".")){
                 const rec=h.audit[l][t][a.split(".").slice(0,2).join(".")].prediction;
                 assert(el.chart.innerHTML.includes((100*rec.relative).toFixed(2)+"%"));
              }
            }
            seen.add(k);
          }
        }
      }
      assert.equal(seen.size,32);visited+=seen.size;el.next.onclick();
    }
  }
}
assert.equal(visited,98304);
console.log("49,152 first outputs checked under both targets, including all audit panels");
