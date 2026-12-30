// Check all selections without requiring browser or network access.
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-mace.html","utf8");
const elements={};
for(const [,id,options] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 const choices=Array.from(options.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
 elements[id]={choices,value:choices[0],addEventListener(event,callback){assert.equal(event,"change");this.change=callback}};
}
const keys=Object.keys(elements);
assert.equal(keys.length,9);
for(const name of ["summary","overall","replicate","status","shares","explain","bars","picked","routes","effects","moves"])elements[name]={};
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
 for(const [k,t] of [["effects",9],["moves",8],["replicate",2]])assert.equal(elements[k].innerHTML.split("<tr").length-1,t);
 assert(elements.status.textContent.includes("정답"));
 assert(elements.shares.innerHTML.includes("/ 96"));
 assert.equal(elements.moves.innerHTML.split('class="pick"').length,2);
 if(elements.host.value+elements.up.value+elements.gate.value==="000")assert(elements.picked.innerHTML.includes(">0.000<"));
 n++;
}
visit(0);
assert.equal(n,3072);
console.log(n,"combinations");
