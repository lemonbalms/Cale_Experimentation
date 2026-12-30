const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=f=>fs.readFileSync("experiments/cale/"+f,"utf8");
const html=read("pivot-ferry.html"),ref=JSON.parse(read("pivot-ferry.json"));
const el=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{value:"0"}]));
el.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
el.cue.value="paraphrase";el.source.value="pair";
const context=vm.createContext({document:{getElementById:x=>el[x]}});
vm.runInContext("var top=globalThis",context);
vm.runInContext(html.split("<script>")[1].split("</script>")[0],context);
const {arms,rows}=JSON.parse(el.data.textContent);
const table=h=>h.split(/<tr[^>]*>/).slice(1).map(tr=>Array.from(tr.matchAll(/<td>(.*?)<\/td>/g),a=>a[1]));
const close=(x,y)=>assert(Math.abs(+x-y)<.0005001);
let count=0;
for(const [stem,row] of Object.entries(rows))for(const f of ["first","last","paraphrase"])for(const a of ["pair","other"])for(const side of [0,1]){
 const l=row.panel[side],v=row[f+l],out=ref.groups[row.panel][f].endings[l].outcomes;
 el.side.value=String(side);el.stem.value=stem;el.cue.value=f;el.source.value=a;
 el.stem.onchange();
 assert(el.title.textContent.startsWith(stem+l));
 for(const k of ["repair","insert"]){
  const t=table(el[k].innerHTML),base=v[arms.indexOf(k==="repair"?a:"clean")][1];
  assert.equal(t.length,5);
  for(const [i,type] of ["gate","up","both","gate186","mirror"].entries()){
   const key=a+"."+k+"."+type;
   const gap=v[arms.indexOf(key)][1];
   close(t[i][2],gap);
   close(t[i][3],gap-base);
  }
 }
 const totals=table(el.totals.innerHTML);
 assert.equal(totals.length,9);
 const keys=["clean",a,...["insert","repair"].flatMap(k=>["gate","up","both"].map(m=>a+"."+k+"."+m)),"undo"];
 for(const [j,key] of keys.entries()){
  for(const [i,field] of ["wins","lost","gained"].entries())assert.equal(+totals[j][1+i],out[key][field]);
 }
 count++;
}
assert.equal(count,2304);
console.log("Checked all 2304 displays and 23040 item contrasts.");
