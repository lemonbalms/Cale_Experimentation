const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=f=>fs.readFileSync("experiments/cale/"+f,"utf8");
const html=read("pivot-port.html"),scan=JSON.parse(read("pivot-ledger.json")),ref=JSON.parse(read("pivot-port.json"));
const el=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{value:"0",querySelector:()=>({focus(){}})}]));
el.comparison.value="positive";el.list.value="JL";el.group.value="JB";el.cue.value=el.frame.value="last";
el.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:x=>el[x]}});
const keys=Object.keys(scan.writes),pct=x=>(x*100).toFixed(1).replace("-0.0","0.0")+"%";
let n=0;
for(const panel of ["JL","JM"])for(const f of ["first","last","paraphrase"])for(const side of [0,1]){
 el.list.value=panel;el.frame.value=f;el.end.value=String(side);
 el.list.onchange();
 const grid=el.attention.innerHTML+el.experts.innerHTML;
 const m=Array.from(grid.matchAll(/data-site="([^"]+)"[^>]*>[^<]*<small>([^<]*)/g));
 assert.equal(m.length,80);
 for(const [,site,value] of m){
  assert.equal(value,pct(scan.data[panel+"."+f][panel[side]].ratio[keys.indexOf(site)]));
  el.attention.onclick({target:{closest:()=>({dataset:{site}})}});
  assert(el.picked.textContent.includes(value));
  n++;
 }
}
assert.equal(n,960);
const conditions={original:ref.groups,...JSON.parse(read("pivot-turn.json")).groups};
for(const c of Object.keys(conditions))for(const panel of ["JB","JD"])for(const f of ["first","last","paraphrase"])for(const side of [0,1]){
 el.comparison.value=c;el.group.value=panel;el.cue.value=f;el.side.value=String(side);el.side.onchange();
 const report=conditions[c][panel][f].endings[panel[side]];
 const table=el.totals.innerHTML.split("<tr>").slice(1).map(tr=>Array.from(tr.matchAll(/<td>(.*?)<\/td>/g),a=>a[1]));
 assert.equal(table.length,12);
 const series=["clean","pair","other","value","gain",...["insert","repair"].flatMap(m=>["gate","up","both"].map(x=>"pair."+m+"."+x)),"undo"];
 for(const [j,k] of series.entries()){
   for(const [i,m] of ["wins","lost","gained"].entries())assert.equal(+table[j][i+1],report.outcomes[k][m]);
 }
 assert(el.result.textContent.includes(pct(report.movement.pair)));
}
console.log("Checked 960 site selections and 36 held-out tables.");
