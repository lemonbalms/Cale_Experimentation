const assert=require("node:assert/strict"), fs=require("node:fs"), vm=require("node:vm");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-sluice.html","utf8"), ui={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
  ui[id]={addEventListener(event,f){this[event]=f},setAttribute(key,v){this[key]=v}};
}
ui.context.value="0";ui.metric.value="near";
const ctx=vm.createContext({document:{getElementById:id=>ui[id]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const {data,fmt}=vm.runInContext("({data,fmt})",ctx);
let checks=0;
for(const [i,g] of data.groups.entries()){
  ui.context.value=String(i);ui.context.change();
  assert.equal(ui.caseArea.hidden,!g.cases.length);
  for(const k of ["near","far","rival"]){
    ui.metric.value=k;ui.metric.change();
    for(let m=0;m<32;m++){
      ui.none.click();
      for(const j of [1,2,4,8,16])if(j&m)ui["b"+j].click();
      assert.equal(ui.mask.textContent,"조합 "+m+" / 31");
      for(const j of [1,2,4,8,16])assert.equal(ui["b"+j]["aria-pressed"],String(!!(m&j)));
      assert.ok(ui.kpis.innerHTML.includes(fmt(g.vector[m])));
      assert.ok(ui.kpis.innerHTML.includes(fmt(g[k].values["mix"+m])));
      assert.ok(ui.weights.innerHTML.includes(fmt(g[k].weights.G7)));
      for(const [j,t] of g.cases.entries()){
        ui.item.value=String(j);ui.item.change();
        assert.ok(ui.duelText.textContent.includes(t.letters));
        const a=data.arms.indexOf("mix"+m);
        const tokens=t.winners[a].map((id,w)=>{
          const v=t.leads[a][w];
          const token=id>=32&&id<=57?String.fromCharCode(id+33):"#"+id;
          return token+(t.ties[a][w]?" 공동":"")+" ("+(v>0?"+":"")+v+")";
        });
        assert.ok(ui.winners.innerHTML.includes("선택 조합</td><td>"+tokens.join("</td><td>")+"</td>"));
      }
      for(const id of ["kpis","weights","sites","sums","transfer","winners"])assert.doesNotMatch(ui[id].innerHTML,/NaN|undefined|Infinity/);
      ui.invert.click();assert.equal(ui.mask.textContent,"조합 "+(31-m)+" / 31");checks++;
    }
  }
}
data.groups[1].cases=[];
ui.context.change();ui.all.click();
assert.ok(ui.caseArea.hidden&&ui.item.disabled);
assert.equal(ui.winners.innerHTML,"");
console.log("PASS",checks,"combinations and an empty cohort");
