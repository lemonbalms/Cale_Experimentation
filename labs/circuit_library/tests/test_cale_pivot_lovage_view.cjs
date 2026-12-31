// Check all selections without requiring browser or network access.
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-lovage.html","utf8");
const elements={};
for(const [,id,options] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 const choices=Array.from(options.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
 elements[id]={choices,value:choices[0],addEventListener(event,callback){assert.equal(event,"change");this.change=callback}};
}
const keys=Object.keys(elements);
assert.equal(keys.length,8);
for(const name of ["panels","cohort","rule","status","shares","title","how","interpret","bars","moves","effects"])elements[name]={};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:id=>elements[id]}});
let n=0;
function visit(i){
 if(i<keys.length){
  for(const v of elements[keys[i]].choices){
   elements[keys[i]].value=v;visit(i+1);
  }
  return;
 }
 elements.code.change();
 const text=JSON.stringify(elements);
 assert(!/undefined|NaN|Infinity/.test(text));
 const size={raw:10,mix:10,head:6,factor:8}[elements.step.value];
 for(const [name,rows] of [["effects",size],["moves",4],["cohort",4]])assert.equal(elements[name].innerHTML.split("<tr").length-1,rows);
 assert(elements.status.textContent.includes("정답"));
 assert(elements.shares.innerHTML.includes("/ 96"));
 assert.equal(elements.moves.innerHTML.split('class="pick"').length,3);
 n++;
}
visit(0);
assert.equal(n,3072);
console.log(n,"combinations");
