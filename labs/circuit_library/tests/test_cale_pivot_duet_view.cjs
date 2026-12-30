const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=f=>fs.readFileSync("experiments/cale/"+f,"utf8");
const html=read("pivot-duet.html"),d=JSON.parse(read("pivot-duet.json"));
const el=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{value:"0"}]));
el.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
el.cue.value="paraphrase";el.letter.value="J";
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:x=>el[x]}});
assert(el.change.textContent.includes("J → Z"));
const rows=JSON.parse(el.data.textContent).rows;
assert.equal(Object.keys(rows).length,192);
const arms=["clean","cut","matched","gate","up","both","gate_ctl","up_ctl","both_ctl","restore"];
const table=h=>h.split(/<tr[^>]*>/).slice(1).map(tr=>Array.from(tr.matchAll(/<td>(.*?)<\/td>/g),a=>a[1]));
let n=0;
for(const stem in rows)for(const frame of ["first","last","paraphrase"])for(const end of "JK"){
 el.cue.value=frame;el.letter.value=end;el.stem.value=stem;el.cue.onchange();
 assert(el.question.textContent.includes(stem+end));
 const a=table(el.items.innerHTML),b=table(el.aggregate.innerHTML),v=rows[stem][frame+end];
 assert.equal(a.length,10);assert.equal(b.length,10);
 for(const [j,arm] of arms.entries()){
   assert(Math.abs(+a[j][2]-v[j][1])<.0005001);
   assert(Math.abs(+a[j][3]-v[j][1]+v[0][1])<.0005001);
   const pair=Object.values(d.groups).map(g=>g[frame].endings[end].outcomes[arm]);
   for(const [k,key] of ["correct","lost","gained"].entries())assert.equal(+b[j][k+1],pair[0][key]+pair[1][key]);
 }
 n++;
}
assert.equal(n,1152);
console.log("Verified all",n,"recipient and instruction selections.");
