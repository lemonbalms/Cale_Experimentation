const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const root="experiments/cale/";
const html=fs.readFileSync(root+"pivot-experts.html","utf8");
const nodes=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
nodes.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
const data=JSON.parse(nodes.data.textContent);
nodes.study.value=1;nodes.panel.value=0;nodes.family.value=-1;nodes.heads.value=2;
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:id=>nodes[id]}});
let views=0,numbers=0;
for(const [s,key] of ["dispatch","injection"].entries()){
 const report=JSON.parse(fs.readFileSync(root+"pivot-"+key+".json","utf8"));
 for(let i=0;i<2;i++)for(let f=-1;f<4;f++)for(let h=0;h<3;h++){
  nodes.study.value=s;nodes.panel.value=i;nodes.family.value=f;nodes.heads.value=h;nodes.family.onchange();
  const src=report.cohorts["AB"[i]].prefixes.margin;
  const all=data[s][i],rows=f<0?all.flat():all[f];
  assert.equal(rows.length,f<0?96:24);
  const sorted=all.flatMap((row,k)=>row.map((_,j)=>24*(s?3-k:k)+j));
  const positions=f<0?sorted:sorted.slice(f*24,f*24+24);
  for(let n=0;n<=rows.length;n++){
   nodes.item.value=n;nodes.item.onchange();
   views++;
   const ids=n?[positions[n-1]]:positions;
   if(n)assert.equal(nodes.sample.textContent,rows[n-1][0].join(" "));
   const v=Object.keys(src.target).map(k=>ids.reduce((a,id)=>a+(h===0?src.target[k][id]:h===1?src.control[k][id]:src.target[k][id]-src.control[k][id]),0)/ids.length);
   const bars=Array.from(nodes.bars.innerHTML.matchAll(/<b>(.+?)<\/b>/g),m=>+m[1]);
   assert.equal(bars.length,s?6:5);numbers+=bars.length;
   for(let j=0;j<v.length;j++)assert(Math.abs(v[j]-bars[j])<=.0000500001);
   assert(Math.abs(Number(nodes.delta.textContent.split("　")[1])-(v[4]-v[0]))<=.0000500001);
  }
 }
}
assert.equal(views,2364);assert.equal(numbers,13002);
for(let j=0;j<3;j++){
 nodes.donor.value=j;nodes.donor.onchange();
 const rows=Array.from(nodes.example.innerHTML.matchAll(/<b>([AE])　(.+?)<\/b>/g),m=>[m[1],Number(m[2])]);
 assert.equal(rows.map(x=>x[0]).join(""),"EEAAEE");
 assert.deepEqual(rows.map(x=>x[1]),[[-.375,-.125,.25,1,-.375,-.375],[-.375,-.125,.375,.875,-.5,-.375],[-.375,-.25,.125,.625,-.375,-.375]][j]);
}
console.log("Verified",views,"views and",numbers,"bars.");
