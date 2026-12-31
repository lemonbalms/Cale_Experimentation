// Check all selections without requiring browser or network access.
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-tulsi.html","utf8");
const elements={};
for(const [,id,options] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 const choices=Array.from(options.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
 elements[id]={choices,value:choices[0],addEventListener(event,callback){assert.equal(event,"change");this.change=callback}};
}
const keys=Object.keys(elements);
assert.equal(keys.length,6);
for(const name of ["summary","status","bars","title","sources","details","scope","loss","rule"])elements[name]={};
const code=html.split("<script>")[1].split("</script>")[0];
const context=vm.createContext({document:{getElementById:id=>elements[id]}});
vm.runInContext(code,context);
const data=vm.runInContext("data",context);
let n=0;
function visit(i){
 if(i<keys.length){
  for(const v of elements[keys[i]].choices){
   elements[keys[i]].value=v;visit(i+1);
  }
  return;
 }
 elements.code.change();
 const v=id=>elements[id].value;
 const k=Number(v("code")),ctx=["change","same","absent"][k>>1];
 const row=data.frames[[v("panel"),ctx,v("word"),v("cue")].join(".")][k%2];
 const op=v("op")+v("producer");
 assert(!/undefined|NaN|Infinity/.test(JSON.stringify(elements)));
 for(const key of [op,op+"Only14",op+"Need14"]){
  const x=row.means[key][0];
  assert(elements.summary.innerHTML.includes(">"+(x>0?"+":"")+x.toFixed(3)+"<"));
 }
 assert(elements.status.textContent.includes("정답"));
 assert.equal(elements.sources.innerHTML.split("<tr>").length,4);
 assert.equal(elements.bars.innerHTML.split('class="line ').length,7);
 n++;
}
visit(0);
assert.equal(n,576);
console.log("PASS",n,"operand selections");
