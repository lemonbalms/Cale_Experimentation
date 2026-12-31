// Verify every list, cue and writer in the standalone HTML.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-senna.html","utf8");
const elements={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 elements[id]={addEventListener(type,f){assert.equal(type,"change");this.change=f}};
}
const scope=vm.createContext({document:{getElementById:k=>elements[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],scope);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",scope)));
assert.equal(elements.cell.innerHTML.match(/<option/g).length,48);
assert.equal(elements.writer.innerHTML.match(/<option/g).length,73);
assert.equal(elements.cell.value,"24");
assert.equal(+elements.writer.value,data.winner);
let count=0;
for(let i=0;i<48;i++){
 elements.cell.value=String(i);elements.cell.change();
 const record=elements.details.innerHTML;
 if(i<24)assert(record.includes("선택에만"));
 else for(const [v] of Object.values(data.cells[i].gaps))assert(record.includes(v.toFixed(3)));
 for(let k=0;k<73;k++){
   elements.writer.value=String(k);elements.writer.change();
   assert.equal(elements.details.innerHTML,record);
   assert.equal(elements.chart.innerHTML.match(/<polyline/g).length,2);
   for(const series of data.values[i])assert(elements.numbers.innerHTML.includes((100*series[k]).toFixed(1)+"%"));
   assert(!/NaN|undefined|Infinity/.test(elements.chart.innerHTML));
   count++;
 }
}
console.log("PASS",count,"offline selections");
