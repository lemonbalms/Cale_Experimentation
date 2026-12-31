// Verify every list, cue and readout in the standalone HTML.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-crossflow.html","utf8");
const elements={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 elements[id]={addEventListener(type,f){assert.equal(type,"change");this.change=f}};
}
const scope=vm.createContext({document:{getElementById:k=>elements[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],scope);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",scope)));
let count=0;
for (let b=0;b<2;b++) for(let ctx=0;ctx<3;ctx++) for(const read of ["live","axis"]){
  for(const [k,v] of Object.entries({block:b,context:ctx,read})){
    elements[k].value=String(v);
    elements[k].change();
  }
  const matrix=data.summary[ctx][read].blocks[b].matrix;
  assert.equal(elements.matrix.innerHTML.match(/class="self"/g).length,4);
  assert.deepEqual([...elements.matrix.innerHTML.matchAll(/<td [^>]*>([^<]+)<\/td>/g)].map(m=>m[1]),matrix.flat().map(x=>x.toFixed(3)));
  assert.equal(elements.cell.innerHTML.match(/<option/g).length,16);
  for(let i=0;i<16;i++){
    elements.cell.value=String(i);
    elements.cell.change();
    const cell=data.cells[b*48+ctx*16+i];
    assert(elements.summary.textContent.includes(cell.word));
    assert(elements.eligibility.textContent.includes(data.limits.gates[b*48+ctx*16+i].quarters.join(", ")));
    assert(elements.overlap.textContent.includes(data.limits.overlap[ctx][read].same.toLocaleString("ko-KR")));
    assert(elements.summary.textContent.includes(cell.code));
    const table=elements.rows.innerHTML;
    assert.equal(table.match(/<tr>/g).length,13);
    assert(!/undefined|NaN|Infinity/.test(table+elements.matrix.innerHTML));
    for(const [k,[d,h,l,g]] of Object.entries(cell[read].arms)){
      assert(table.includes(d.toFixed(4)+'</td><td>'+h+'</td><td>'+l+'</td><td>'+g+'</td>'),k);
    }
    count++;
  }
}
console.log("PASS",count,"offline selections and 12 transport matrices");
