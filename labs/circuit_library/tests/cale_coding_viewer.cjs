const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync("experiments/cale/coding.html","utf8");
const dom={};
for(const [,id] of page.matchAll(/id="([^"]+)"/g))dom[id]={addEventListener(type,fn){this.update=fn;}};
dom.switches.children=Array.from({length:5},()=>({focus(){}}));
const ctx=vm.createContext({document:{getElementById:id=>dom[id]}});
vm.runInContext(page.split("<script>")[1].split("</script>")[0],ctx);
assert.ok(dom.verdict.textContent.includes("C까지만"));
assert.ok(dom.result.textContent.includes("28,432"));
for(let k=0;k<5;k++){
 dom.switches.update({target:{closest:()=>({dataset:{key:String(k)}})}});
 const values=Array.from(dom.grid.innerHTML.matchAll(/<span class="[^"]*">([^<]+)<\/span>/g),x=>Number(x[1]));
 assert.equal(values.length,36);
 const v=[1,1,0,0];if(k)v[k-1]=0;
 assert.deepEqual(values.slice(0,4),v);
 assert.deepEqual(values.slice(4,8),v);
 assert.deepEqual(values.slice(16,24),values.slice(4,12));
 assert.deepEqual(values.slice(8,12),k===1?[0,1,1,1]:k===2?[1,1,1,0]:[1,1,1,1]);
 assert.equal(dom.verdict.textContent.includes("다른 결과"),values.slice(32).join()!==values.slice(8,12).join());
 if(k===2)assert.deepEqual(values.slice(32),[1,1,1,1]);
}
console.log("Verified four erasures and unmodified example");
