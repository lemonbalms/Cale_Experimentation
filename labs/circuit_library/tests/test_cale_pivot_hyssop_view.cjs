// Check all selections without requiring browser or network access.
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-hyssop.html","utf8");
const elements={};
for(const [,id,options] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 const choices=Array.from(options.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
 elements[id]={choices,value:choices[0],addEventListener(event,callback){assert.equal(event,"change");this.change=callback}};
}
const keys=Object.keys(elements);
assert.equal(keys.length,5);
for(const name of ["summary","status","bars","match","sources","details","scope","loss","rule"])elements[name]={};
for(let i=0;i<4;i++)elements["s"+(i+1)]={addEventListener(event,cb){assert.equal(event,"click");this.click=cb},setAttribute(k,v){assert.equal(k,"aria-pressed");this.pressed=v}};
const code=html.split("<script>")[1].split("</script>")[0];
const context=vm.createContext({document:{getElementById:id=>elements[id]}});
vm.runInContext(code,context);
const data=vm.runInContext("data",context);
let n=0,last=9;
function visit(i){
 if(i<keys.length){
  for(const v of elements[keys[i]].choices){
   elements[keys[i]].value=v;visit(i+1);
  }
  return;
 }
 elements.code.change();
 const v=id=>elements[id].value;
 const k=Number(v("code")),ctx=["change","same","absent"][k>>1],bg=v("bg");
 const row=data.frames[[v("panel"),ctx,v("word"),v("cue")].join(".")][k%2];
 for(let mask=0;mask<16;mask++){
  for(let j=0;j<4;j++)if((mask^last)&(1<<j)){
   const button=elements["s"+(j+1)];button.click();
   assert.equal(button.pressed,String(!!(mask&(1<<j))));
  }
  last=mask;
  assert(!/undefined|NaN|Infinity/.test(JSON.stringify(elements)));
  const state=bg+(mask===15?"7":mask?"m"+mask:"0");
  const wins=row.matrix[state].reduce((s,r)=>s+r[0],0);
  assert(elements.summary.innerHTML.includes(">"+wins+" / 96<"));
  const d=row.delta[state][0]-row.delta[bg+"0"][0];
  assert(elements.summary.innerHTML.includes(">"+(d>0?"+":"")+d.toFixed(3)+"<"));
  assert.equal(elements.sources.innerHTML.split("<tr>").length,5);
  assert(elements.status.textContent.includes("정답"));
  assert.equal(elements.bars.innerHTML.split('class="line ').length,9);
  n++;
 }
}
visit(0);
assert.equal(n,1536);
console.log("PASS",n,"interactive subsets");
