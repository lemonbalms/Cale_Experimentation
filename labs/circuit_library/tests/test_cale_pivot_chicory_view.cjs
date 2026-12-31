// Verify every list, cue and readout in the standalone HTML.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-chicory.html","utf8");
const elements={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 elements[id]={addEventListener(type,f){assert.equal(type,"change");this.change=f}};
}
const scope=vm.createContext({document:{getElementById:k=>elements[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],scope);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",scope)));
assert.equal(elements.cell.innerHTML.match(/<option/g).length,48);
let count=0;
for(let i=0;i<48;i++){
 elements.cell.value=String(i);elements.cell.change();
 for(const read of ["live","axis"]){
   elements.read.value=read;elements.read.change();
   const record=elements.details.innerHTML;
   assert.equal(record.match(/<tr>/g).length,8);
   assert.equal(record.match(/class="track"/g).length,8);
   assert(!/NaN|undefined|Infinity/.test(record));
   for(const [v,neg,pos,to,from] of Object.values(data.cells[i][read].changes)){
     assert(record.includes(v.toFixed(4)));
     assert(record.includes(from+" → "+to));
     assert(record.includes(neg?"감소":pos?"증가":"보류"));
   }
   count++;
 }
}
console.log("PASS",count,"offline selections");
