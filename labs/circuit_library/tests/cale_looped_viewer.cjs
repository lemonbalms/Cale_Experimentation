const assert=require("node:assert/strict"),vm=require("node:vm"),fs=require("node:fs");
const page=fs.readFileSync("experiments/cale/looped.html","utf8");
const dom={};
for(const [,id] of page.matchAll(/id="([^"]+)"/g)){
  dom[id]={selectedIndex:0,style:{},addEventListener(type,fn){this.act=fn;},setAttribute(k,v){this[k]=v;}};
}
const ctx=vm.createContext({document:{getElementById:id=>dom[id]}});
vm.runInContext(page.split("<script>")[1].split("</script>")[0],ctx);
const records=structuredClone(vm.runInContext("records",ctx));
assert.equal(records.length,6);
for(const [i,r] of records.entries()){
  dom.picker.selectedIndex=i;
  dom.picker.act();
  assert.equal(dom.reset["aria-pressed"],"false");
  assert.equal(r.changed,[70,0,6,0,4,0][i]);
  assert.equal(r.answers[0],r.answers[2]);
  for(const reset of [false,true,false]){
    assert.equal(dom.reset["aria-pressed"],String(reset));
    assert.equal(dom.map0.innerHTML===dom.map1.innerHTML,reset||!r.changed);
    for(const col of [0,1]){
      const printed=dom["map"+col].innerHTML;
      const grid=r.answers[reset&&col?2:col];
      assert.equal((printed.match(/<rect/g)||[]).length,r.side**2);
      assert.ok(dom["legend"+col].innerHTML.includes(grid.split("o").length+"걸음"));
      assert.equal((printed.match(/#ba5421/g)||[]).length,reset?0:[35,0,3,0,1,0][i]+(i===4&&col===0?2:0));
      assert.equal(printed.includes("<path "),!reset&&i===4&&col===1);
    }
    dom.reset.act();
  }
}
const readout=JSON.parse(fs.readFileSync("experiments/cale/looped-loss.json","utf8"));
assert.equal(readout.exact_both,1000);
assert.equal(readout.cells,900000);
const savedMap=dom.map1.innerHTML;
for(const active of [false,true,false]){
  assert.equal(dom.rounding["aria-pressed"],String(!active));
  assert.equal(dom.scale["aria-pressed"],String(active));
  assert.equal(dom.rates.innerHTML.includes("97.7%"),!active);
  assert.equal(dom.rates.innerHTML.includes("45.4%"),!active);
  assert.equal((dom.rates.innerHTML.match(/<b>0%/g)||[]).length,active?3:1);
  const loss=readout.mean_cross_entropy_nats[active?20:1];
  assert.ok(dom.loss.textContent.includes(active?loss.toExponential(3):loss.toFixed(5)));
  assert.ok(dom.loss.textContent.includes("1,000개 모두 정답"));
  assert.equal(dom.map1.innerHTML,savedMap);
  dom.rounding.act();
  dom.scale.act();
}
console.log("6 mazes, 18 edited/restored views, rounding and readout toggles verified");
