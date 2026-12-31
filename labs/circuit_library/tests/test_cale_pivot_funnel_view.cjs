const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-funnel.html","utf8");
const ui={};
for (const [,id] of html.matchAll(/id="(\w+)"/g))ui[id]={addEventListener(k,fn){this[k]=fn}};
ui.context.value="0";
ui.origin.value="late";
ui.cohort.value="fresh";
ui.unit.value="nativeGap";
ui.metric.value="near";
const ctx=vm.createContext({document:{getElementById:id=>ui[id]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const {data,fmt,signed}=vm.runInContext("({data,fmt,signed})",ctx);
let count=0;
function checkCases(rows){
  assert.equal(ui.item.disabled,rows.length===0);
  assert.equal(ui.caseArea.hidden,rows.length===0);
  for(const [i,t] of rows.entries()){
    ui.item.value=String(i);ui.item.change();
    assert.ok(ui.duelText.textContent.includes(t.letters));
    assert.equal(ui.detail.hidden,!t.exact);
    assert.equal((ui.winners.innerHTML.match(/<tr/g)||[]).length,6);
    if(!t.exact)assert.equal(ui.caseTable.innerHTML,"");
    else for(const u of ["nativeGap","highGap"]){
      ui.unit.value=u;ui.unit.change();
      assert.equal((ui.caseTable.innerHTML.match(/<tr/g)||[]).length,11);
      for(const k of ["native","sum38","arithmetic"])assert.ok(ui.caseTable.innerHTML.includes("<td>"+t[u][k].map(signed).join("</td><td>")+"</td>"));
    }
    count++;
  }
}
for(const [i,g] of data.groups.entries())for(const s of ["late","markers"])for(const k of ["near","far","rival"]){
  ui.context.value=String(i);ui.context.change();
  ui.origin.value=s;ui.origin.change();
  ui.metric.value=k;ui.metric.change();
  for(const id of ["counts","writes"])assert.equal((ui[id].innerHTML.match(/<tr/g)||[]).length,6);
  assert.equal((ui.head.innerHTML.match(/<tr/g)||[]).length,7);
  assert.equal((ui.errors.innerHTML.match(/class="bar"/g)||[]).length,9);
  assert.ok(ui.head.innerHTML.includes(fmt(g[s][k].v.p123)));
  assert.ok(ui.writes.innerHTML.includes(fmt(g[s][k].v["38AttOnly"])));
  for(const id of ["writes","counts","head","errors","kpis"])assert.doesNotMatch(ui[id].innerHTML,/undefined|NaN|Infinity/);
  checkCases(g.cases.filter(c=>c.source===s));
}
ui.cohort.value="old";ui.cohort.change();
checkCases(data.replay);
data.replay=[];ui.cohort.change();
checkCases([]);
console.log("PASS 12 comparisons and",count,"case views");
