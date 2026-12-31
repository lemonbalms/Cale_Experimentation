const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-transit.html","utf8");
const ui={};
for (const [,id] of html.matchAll(/id="(\w+)"/g))ui[id]={addEventListener(event,fn){this[event]=fn}};
ui.context.value="0";ui.metric.value="near";
const ctx=vm.createContext({document:{getElementById:k=>ui[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const {data,fmt}=vm.runInContext("({data,fmt})",ctx);
for(const [i,g] of data.groups.entries())for(const k of ["near","far"]){
  ui.context.value=String(i);ui.context.change();
  ui.metric.value=k;ui.metric.change();
  assert.equal((ui.flow.innerHTML.match(/class="step"/g)||[]).length,3);
  for(const key of ["late","early0.only","early0.38.only"])assert.ok(ui.flow.innerHTML.includes(fmt(g[k].values[key][0])));
  assert.equal((ui.criteria.innerHTML.match(/<li>/g)||[]).length,15);
  assert.equal((ui.compare.innerHTML.match(/<tr/g)||[]).length,4);
  assert.equal((ui.ranks.innerHTML.match(/<tr/g)||[]).length,5);
  assert.ok(ui.events.textContent.includes(String(g.events.native.asymmetric)));
  for(const id of ["flow","clamp","compare","ranks","criteria","status","overall"])assert.doesNotMatch(ui[id].innerHTML,/undefined|NaN|Infinity/);
}
console.log("PASS 4 serial contrasts and 60 directional indicators");
