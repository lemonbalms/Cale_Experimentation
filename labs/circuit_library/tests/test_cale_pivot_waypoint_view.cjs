// Check the local dashboard without a live model or a network.
const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-waypoint.html","utf8");
const ui={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
  ui[id]={addEventListener(k,f){this[k]=f},querySelector(){return {focus(){}}}};
}
ui.group.value="0";ui.site.value="late";ui.metric.value="end";
const ctx=vm.createContext({document:{getElementById:k=>ui[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const {data,fmt}=vm.runInContext("({data,fmt})",ctx);
let count=0;
for(const [j,row] of data.groups.entries())for(const m of ["end","listSecond","sequenceSecond"])for(const s of ["word","late"]){
  for(const [id,v] of [["group",String(j)],["metric",m],["site",s]]){
    ui[id].value=v;
    ui[id].change();
  }
  for(const layer of data.layers){
    const id=layer+"."+s;
    ui.layers.click({target:{closest(){return {dataset:{layer}}}}});
    assert.ok(ui.verdict.textContent.includes("재전달까지 통과 "+(row[m].passed[id+".mediated"]||0)+"/"+row.n));
    assert.equal(ui.layers.innerHTML.match(/aria-pressed="true"/g).length,1);
    assert.ok(ui.gaps.innerHTML.includes(fmt(row[m].ci.home[1]-row[m].ci[id+".open.put"][1])));
    assert.ok(ui.ranks.innerHTML.includes(row.direct[id].won+"/"+row.direct[id].n));
    assert.equal(ui.ranks.innerHTML.split("</tr>").length,6);
    assert.equal(ui.bars.innerHTML.split('class="bar"').length,11);
    for(const e of Object.values(ui))assert.doesNotMatch((e.innerHTML||"")+(e.textContent||""),/NaN|undefined|Infinity/);
    count++;
  }
}
assert.equal(count,252);
console.log("OK",count,"views");
