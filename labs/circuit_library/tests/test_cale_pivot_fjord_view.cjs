// Every switch set, selected study, control, head, mode and cell.
const vm=require("node:vm"),assert=require("node:assert/strict"),fs=require("node:fs");
const html=fs.readFileSync("experiments/cale/pivot-fjord.html","utf8");
const e={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)) e[id]={addEventListener(type,cb){this[type]=cb}};
const ctx=vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",ctx)));
const joint=vm.runInContext("interaction",ctx);
const demo=Array.from({length:16},(_,i)=>[7+Number(!!(i&8))+2*(i&1)+((i&9)===9?((i&4)?3:-2):0)]);
assert.deepEqual([0,2,4,6].map(i=>joint(demo,i)),[-2,-2,3,3]);
const delta=(a,i)=>a[i][0]+a[i+9][0]-a[i+1][0]-a[i+8][0];
let n=0;
for (let c=0;c<3;c++) for(const r of ["live","fixed"]) for(const h of ["6","7"]) for(const b of ["raw","within","peer","active"]){
 for(const [k,v] of Object.entries({context:c,read:r,head:h,bar:b})){
  e[k].value=String(v);e[k].change();
 }
 const d=data[c];
 assert.equal(e.grid.innerHTML.match(/<button/g).length,16);
 assert.equal(e.factors.innerHTML.match(/<tr>/g).length,4);
 assert.equal(e.shares.innerHTML.match(/<tr>/g).length,4);
 assert.equal(e.interaction.innerHTML.match(/<tr>/g).length,2);
 for(const i of [0,2,4,6]){
  const values=d.cells.map(z=>delta(z[r][h],i));
  assert(Math.abs(joint(d[r].grid[h],i)-values.reduce((x,y)=>x+y,0)/16)<1e-7);
 }
 for(const i of [0,2]){
  const flips=d.cells.filter(z=>delta(z[r][h],i)<-1e-8&&delta(z[r][h],i+4)>1e-8).length;
  assert(e.interaction.innerHTML.includes("<td>"+flips+" / 16</td>"));
 }
 assert.equal(e.scope.textContent.includes("주 검증"),c===0&&r==="live"&&b==="peer");
 for(let m=0;m<16;m++){
  e.grid.click({target:{closest:t=>({dataset:{mask:m}})}});
  assert(e.grid.innerHTML.includes('data-mask="'+m+'" aria-pressed="true"'));
  const [x,hits]=d[r].grid[h][m];
  assert(e.status.textContent.includes(x.toFixed(3)));
  assert(e.explain.textContent.includes("단독 정답 "+hits+" /"));
  for(const [i,z] of d.cells.entries()){
   e.cell.value=String(i);e.cell.change();
   const [v,w]=z[r][h][m];
   assert(e.local.textContent.includes(v.toFixed(3)+" · 단독 정답 "+w+" /"));
   assert(e.local.textContent.includes(z.quarters.join(", ")));
   assert(e.joint.textContent.startsWith(h+"번 · 묶음 "+z.block));
   for(const j of [m&2,(m&2)|4]){
    const value=delta(z[r][h],j);
    assert(Math.abs(value-joint(z[r][h],j))<1e-7);
    assert(e.joint.textContent.includes(joint(z[r][h],j).toFixed(3)));
   }
   n++;
  }
 }
}
assert.equal(n,12288);
console.log("PASS",n,"offline selections");
