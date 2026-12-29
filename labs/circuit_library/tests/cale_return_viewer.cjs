const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const html=fs.readFileSync("experiments/cale/return.html","utf8");
const dom={};
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
  dom[id]={selectedIndex:0,setAttribute(k,v){this[k]=v},addEventListener(t,fn){this.act=fn}};
}
const ctx=vm.createContext({document:{getElementById:id=>dom[id]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
for(const i of [0,1]){
  dom.size.selectedIndex=i;
  dom.size.act();
  for(const k of ["repair","wrong_return","restore"]){
    dom[k].act();
    assert.equal(dom[k]["aria-pressed"],"true");
    assert.equal((dom.bands.innerHTML.match(/pair good/g)||[]).length,k==="wrong_return"?0:4);
    assert.equal(dom.rate1.className.includes("ok"),k!=="wrong_return");
    for(const j of [0,1])assert.equal(dom["grid"+j].innerHTML.split("<rect ").length-1,i?900:25);
    assert.equal(dom.grid0.innerHTML===dom.grid1.innerHTML,false);
    assert.ok(!dom.grid1.innerHTML.includes("undefined"));
  }
}
console.log("Verified six edited or restored comparisons and direction labels");
