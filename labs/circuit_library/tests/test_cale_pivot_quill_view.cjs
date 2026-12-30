// Check every panel, instruction, metric and channel against both reports.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=f=>fs.readFileSync("experiments/cale/pivot-quill"+f,"utf8");
const html=read(".html"),w=JSON.parse(read(".json")),p=JSON.parse(read("-path.json"));
const el=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{value:"0"}]));
el.cue.value="last";el.metric.value="loss";
el.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:x=>el[x]}});
let n=0;
for(const [i,name] of Object.keys(w.groups).entries())for(const cue of ["last","first","paraphrase"])for(const m of ["drop","loss"])for(let k=0;k<16;k++){
 el.panel.value=String(i);el.cue.value=cue;el.metric.value=m;el.rank.value=String(k);el.rank.onchange();
 const b=w.banks[Math.floor(i/2)],d=w.groups[name][cue].outcomes,h=p.groups[name][cue];
 const cells=[...el.grid.innerHTML.matchAll(/class="([^"]*)"/g)].map(a=>a[1]);
 assert.equal(cells.length,512);
 assert.equal(cells[b.ids[k]],"key focus");
 assert.equal(cells[b.matched[k]],"ctrl focus");
 assert.equal(cells.filter(x=>x.startsWith("key")).length,16);
 assert.equal(cells.filter(x=>x.startsWith("ctrl")).length,16);
 const bars=[...el.bars.innerHTML.matchAll(/<b>(.*?)<\/b>/g)].map(a=>Number(a[1]));
 assert.equal(bars.length,10);
 ["rank"+k,"pair"+k,"columns","matched","foreign","matrix","other_matrix","output","union","zero"].forEach((a,r)=>assert(Math.abs(d[a][m]-bars[r])<.00005001));
 const rows=el.scores.innerHTML.split("<tr>").slice(1);
 assert.equal(rows.length,7);
 ["clean","columns","parallel","cross","rest","other","restore"].forEach((a,r)=>{
  const values=[...rows[r].matchAll(/<td>(.*?)<\/td>/g)].slice(1).map(z=>Number(z[1]));
  const x=h.outcomes[a];
  assert.deepEqual(values.slice(0,3),[x.correct,x.lost,x.gained]);
  assert(Math.abs(values[3]-x.lead)<.00005001);
 });
 assert(el.errors.textContent.includes((100*h.dose.parallel.max).toFixed(3)+"%"));
 assert.equal(el.signal.textContent.includes("재현됐습니다"),w.single_columns[name.slice(0,4)].includes(b.ids[k]));
 n++;
}
assert.equal(n,384);
console.log("Checked",n,"selections, 3840 bars and 2688 outcome rows.");
