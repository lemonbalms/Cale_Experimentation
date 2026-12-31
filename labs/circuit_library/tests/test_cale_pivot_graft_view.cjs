// Exercise the actual offline script for every combination of list, cue and layout.
const fs=require("node:fs"), assert=require("node:assert/strict"),vm=require("node:vm");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-graft.html","utf8");
const ui={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 ui[id]={addEventListener(k,f){this[k]=f;},querySelectorAll(){return [];}};
}
for(const [k,v] of Object.entries({panel:"0",sample:"0",word:"0",layout:"0",cue:"0",stage:"live",match:"size_",edit:"flip"}))ui[k].value=v;
const ctx=vm.createContext({document:{getElementById:k=>ui[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const {data,choose,selected,fmt}=vm.runInContext("({data,choose,selected,fmt})",ctx);
let tests=0;
const gates=Object.keys(data.groups);
for(let i=0;i<48;i++){
 const r=data.rows[i];ui.panel.value=String(r.context);
 for(const stage of ["live","fixed"]){
  ui.stage.value=stage;
  for(let n=0;n<96;n++){
   ui.gate.value=gates[n%gates.length];ui.match.value=n%2?"":"size_";
   ui.edit.value=["cut","flip","sameN","crossN"][n%4];
   choose(i,n);
   assert.deepEqual(Array.from(selected()),[i,n]);
   const seq=r.lists[n],q=r.cue==="first"?0:5;
   assert.equal(ui.extra.textContent,seq[2][q]+" − "+seq[2][5-q]);
   const rival=r.context===1?data.rows[i^1].lists[n][0][q]:seq[0][5-q];
   assert.equal(ui.target.textContent,seq[0][q]+" − "+rival);
   const cells=ui.cases.innerHTML.split("</tr>");
   assert.equal(cells.length,10);
   for(const [j,t] of r[stage].scores[n].entries()){
    assert(cells[j].includes(fmt(t[0])) && cells[j].includes(fmt(t[1])));
   }
   assert.equal(ui.portable.textContent,data.panels[r.context][stage].gates.portable+" / 16");
   assert(!/NaN|undefined/.test(ui.cases.innerHTML+ui.why.textContent+ui.homeBars.innerHTML));
   if(n===0) for(const key of ["find","back"])if(!ui[key].disabled){
      ui[key].onclick();
      const [idx,m]=selected(),s=data.rows[idx][stage].scores[m];
      assert.equal(data.rows[idx].context,r.context);
      assert(s[0][5]&&!s[2][5]&&(key!=="back"||s[3][5]));
   }
   tests++;
  }
 }
}
assert.equal(tests,9216);
console.log("PASS",tests,"prompt and suffix selections");

// Post hoc audit of actual winner changes under raw positive UV grafts.
// A token in a tie is never a unique winner, even when it is listed first.
const native=data.arms.indexOf("native"), positive=data.arms.indexOf("novelP");
assert(native>=0&&positive>=0);
const winner=a=>a[4]>0?a[2]:null;
assert.equal(winner([0,0,32,33,0]),null);
for(const context of [0,2]) {
 const outcomes={inputs:0,original:0,after:0,retained:0,newWinner:0,fromCorrect:0};
 for(const r of data.rows.filter(r=>r.context===context)) {
  for(const [n,scores] of r.live.scores.entries()){
   const uv=r.lists[n][2], ids=[uv.charCodeAt(0)-33,uv.charCodeAt(5)-33];
   const a=winner(scores[native]),b=winner(scores[positive]);
   outcomes.inputs++;
   if(ids.includes(a)) outcomes.original++;
   if(!ids.includes(b)) continue;
   outcomes.after++;
   if(b===a) outcomes.retained++;
   else {
    outcomes.newWinner++;
    if(scores[native][5]) outcomes.fromCorrect++;
    console.log("New UV winner", (r.block-1)*96+n+1, r.word, r.cue, r.placement,
      r.lists[n], String.fromCharCode(b+33));
   }
  }
 }
 const table=data.panels[context].live.novelTop;
 assert.equal(outcomes.inputs,1536);
 assert.equal(outcomes.original,table.native);
 assert.equal(outcomes.after,table.novelP);
 assert.equal(outcomes.retained+outcomes.newWinner,outcomes.after);
 console.log(context===0?"BX":"XY",outcomes);
}
