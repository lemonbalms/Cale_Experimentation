// Check all selections without requiring browser or network access.
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-caraway.html","utf8");
const elements={};
for(const [,id,options] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 const choices=Array.from(options.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
 elements[id]={choices,value:choices[0],addEventListener(event,callback){assert.equal(event,"change");this.change=callback}};
}
const keys=Object.keys(elements);
assert.equal(keys.length,7);
for(const name of ["overall","status","effects","edits","pairs","bars","matrix","angle","explain","shares","precision"])elements[name]={};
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
 for(const [k,t] of [["effects",7],["matrix",4],["precision",2],["edits",8],["pairs",5]])assert.equal(elements[k].innerHTML.split("<tr>").length-1,t);
 assert(elements.status.textContent.includes(" / 96"));
 const count={reader:"4,574",up:"4,587",gate:"4,506"}[elements.method.value];
 assert(elements.overall.textContent.includes(count));
 n++;
}
visit(0);
assert.equal(n,1152);
console.log(n,"combinations");
