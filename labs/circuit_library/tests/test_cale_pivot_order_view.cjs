// Recount every visible field under both recipient roles.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=s=>fs.readFileSync("experiments/cale/pivot-"+s,"utf8");
const html=read("order.html"),el={};
for(const [,id] of html.matchAll(/ id="([a-z]+)"/g)){
 assert(!el[id]);
 el[id]={parentElement:{},setAttribute(k,v){this[k]=v},querySelector(){return {focus(){}}},scrollIntoView(){}};
}
el.data.textContent=html.match(/type="application\/json">(.+?)<\/script>/s)[1];
const d=JSON.parse(el.data.textContent);
el.group.value=el.turn.value=el.role.value="0";el.order.value="ends";el.fmt.value="copy";
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:k=>el[k]}});
const click=(id,k,n)=>el[id].onclick({target:{closest:()=>({dataset:{[k]:n}})}});
let total=0;
for(const [stage,tab] of ["base","cross","perm"].entries()){
 const report=JSON.parse(read(["order","foreign","permute"][stage]+".json"));
 el[tab].onclick();el.demo.onclick();
 if(stage){
   assert(el.top.textContent.startsWith(stage===1?"S":"L"));
   click("grid","arm",stage===1?1:5);
   assert(el.top.textContent.startsWith(stage===1?"L":"P"));
 }
 el[tab].onclick();
 el.prev.onclick();assert.equal(el.jump.value,96);el.next.onclick();
 click("items","item",71);assert.equal(el.jump.value,72);el.jump.value=1;el.jump.onchange();
 for(const group of [0,1])for(const t of [0,1])for(const role of stage?[0,1]:[0])for(const fmt of [["base"],["copy","koA"],["ends","middle"]][stage]){
   const g=318+stage*2+group;
   el.group.value=group;el.role.value=role;el.turn.value=t;
   if(stage===1)el.fmt.value=fmt;
   if(stage===2)el.order.value=fmt;
   el.group.onchange();
   const keys=stage===0?Object.keys(d.prompts):stage===1?d.arms:d.perm.arms;
   const panel=stage===0?d.native[g]:stage===1?d.cross[g]:d.perm.data[g];
   for(let n=0;n<96;n++){
     assert.equal(el.jump.value,n+1);
     const rows=el.grid.innerHTML.split('<button class="line" data-arm="').slice(1);
     assert.equal(rows.length,keys.length);
     for(const [ix,row] of rows.entries()){
       const a=keys[ix],s=report.cohorts[g].scores;
       const v=stage===0?s[a]:s[fmt][role][a];
       const out=stage===0?panel.results[a].answers[t][n]:panel.result[fmt][n][ix*4+2*role+t];
       const counts=stage===0?[v.position.native[t],v.alpha.native[t]]:stage===1?[v.native[t],v.other[t],v.donor[t],v.same[t]]:[v.native[t],v.other[t],v.left[t],v.right[t]];
       counts.push(96-counts.reduce((a,b)=>a+b));
       assert(row.includes(counts.map(v=>"<span>"+v+"</span>").join("")+"<b>"+out+"</b>"));
       if(n===0||n===95){
         click("grid","arm",ix);
         assert(el.top.textContent.startsWith(out+"　"));
         assert(!el.condition.textContent.includes("undefined"));
         assert.equal(el.items.innerHTML.split("data-item=").length,97);
         for(const [j,color] of ["orig","opp","foreign","same"].slice(0,counts.length-1).entries())
           assert.equal(el.items.innerHTML.split('class="'+color+'"').length-1,counts[j]);
       }
       total++;
     }
     el.next.onclick();
   }
 }
}
assert.equal(total,57600);
console.log("Verified 57,600 choices, all role and direction totals, original and altered list positions");
