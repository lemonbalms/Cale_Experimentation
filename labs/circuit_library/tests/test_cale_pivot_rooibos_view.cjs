// Verify all 3 x (8+4+4) x 2 x 2 x 2 x 10 selections offline.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-rooibos.html","utf8");
const elements={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 elements[id]={addEventListener(type,f){assert.equal(type,"change");this.change=f}};
}
function choices(s){
 return Array.from(s.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
}
for(const [,id,s] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 elements[id].innerHTML=s;elements[id].value=choices(s)[0];
}
const sandbox=vm.createContext({document:{getElementById:k=>elements[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],sandbox);
const data=vm.runInContext("data",sandbox);
const keys=["context","panel","code","word","cue","op","producer"];
let n=0;
function visit(i){
 if(i<keys.length){
  const k=keys[i],o=elements[k];
  for(const v of choices(o.innerHTML)){
   o.value=v;o.change();visit(i+1);
  }
  return;
 }
 const [ctx,panel,code,word,cue,op,source]=keys.map(k=>elements[k].value);
 const block=Math.floor(Number(code)/2);
 assert(panel==="all"||Math.ceil(block/2)===Number(panel));
 const frame=data.frames[[block,ctx,word,cue].join(".")][code%2];
 const tag=op+source;
 const fmt=x=>">"+(x>0?"+":"")+x.toFixed(3)+"<";
 for(const k of [tag,tag+"Only14",tag+"Need14"])
    assert(elements.detail.innerHTML.includes(fmt(frame.gap[k])));
 const info=data.cases[ctx][panel];
 assert(elements.path.innerHTML.includes(fmt(info.gap.putinput)));
 assert(elements.cell.textContent.includes(frame.n+"/96"));
 assert(elements.sources.innerHTML.includes(fmt(frame.edits.cuth22)));
 assert(elements.recovery.innerHTML.includes("<th>37층</th><td>"+info.layers["37"].totals.losses+"</td>"));
 assert.equal(elements.bars.innerHTML.split('class="line"').length,10);
 assert(!/NaN|undefined|Infinity/.test(JSON.stringify(elements)));
 n++;
}
visit(0);
assert.equal(n,3840);
console.log("PASS",n,"offline selections");
