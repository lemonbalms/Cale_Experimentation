// Exercise every score and compare both selected metrics with the saved recount.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=f=>fs.readFileSync("experiments/cale/pivot-"+f,"utf8");
const html=read("value.html"),el={};
for(const [,id] of html.matchAll(/ id="([a-z]+)"/g)){
  assert(!el[id]);
  el[id]={setAttribute(k,v){this[k]=v},querySelector(){return {focus(){}}},scrollIntoView(){}};
}
el.data.textContent=html.match(/type="application\/json">(.+?)<\/script>/s)[1];
const panels=JSON.parse(el.data.textContent);
el.prompt.value="A";el.panel.value=0;el.turn.value=1;el.metric.value=2;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>el[id]}});
const signed=x=>(x>0?"+":"")+x.toFixed(3);
const click=(id,field,value)=>el[id].onclick({target:{closest:()=>({dataset:{[field]:value}})}});
let reviewed=0;
assert.equal(el.top.textContent,"V");
assert.equal(el.total.textContent,"55 / 96");
click("paths","bit",2);
assert.equal(el.total.textContent,"14 / 96");
click("paths","bit",3);
assert.equal(el.top.textContent,"N");
assert.equal(el.total.textContent,"16 / 96");
for(const [i,key] of ["vsplit","vcontrol","vrank"].entries()){
  const ref=JSON.parse(read(key+".json"));
  el[["split","control","rank"][i]].onclick();
  for(const n of [96,97,0,"",1.5,1]){
    el.jump.value=n;el.jump.onchange();assert.equal(el.jump.value,n===1?1:96);
  }
  el.prev.onclick();assert.equal(el.jump.value,96);el.next.onclick();
  for(const j of [0,1])for(const l of "AB")for(const t of [0,1]){
    el.panel.value=j;el.prompt.value=l;el.turn.value=t;
    const g=300+2*i+j,p=panels[g],h=ref.cohorts[g];
    assert.deepEqual(p.replicated,ref.replicated);
    for(const m of [1,2]){
      el.metric.value=m;el.metric.onchange();
      assert.equal(!el.source.textContent,h.gate[l].pass);
      const metric=m===1?"native":"other";
      for(let k=0;k<96;k++){
        assert.equal(el.jump.value,k+1);
        const item=p.trials[l][t][k];
        assert.equal(el.goal.textContent,p.words[k][3*(m===1?t:1-t)]);
        const listed=new Set();
        for(const id of ["grid","more"]){
          for(const row of el[id].innerHTML.split('<button class="row" data-arm="').slice(1)){
            const a=Number(row.split('"')[0]),label=p.arms[a],value=item[a],num=h.scores[l][label][metric][t];
            assert(row.includes("<b>"+num+"</b>"));
            assert(row.startsWith(String(a)+'"'));
            assert(row.includes("</span><span>"+value[0]+"</span><span>"+signed(value[m])+"</span></button>"));
            if(!listed.has(a)){
              listed.add(a);reviewed++;
              if(k===0||k===95){
                click(id,"arm",a);
                assert.equal(el.total.textContent,num+" / 96");
                assert.equal(el.gap.textContent,signed(value[m]));
                assert.equal(el.top.textContent,value[0]);
              }
            }
          }
        }
        assert.equal(listed.size,32);el.next.onclick();
      }
    }
  }
}
assert.equal(reviewed,147456);
console.log("Checked 73,728 outcomes, both metrics, every arm and all panel controls");
