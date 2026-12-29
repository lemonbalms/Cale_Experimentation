// Cross-check the displayed eight corners against the signed, row-indexed exchanges.
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const base="experiments/cale/";
const page=fs.readFileSync(base+"split-context.html","utf8");
const report=JSON.parse(fs.readFileSync(base+"split-context.json","utf8"));
const dom=Object.fromEntries([...page.matchAll(/id="([a-z]+)"/g)].map(m=>[m[1],{}]));
dom.data.textContent=page.split('id="data">')[1].split("</script>")[0];
dom.group.value="206";dom.slot.value="0";dom.pair.value=1;
const api=vm.runInNewContext(page.split("<script>")[1].split("</script>")[0]+"\n({pick,data,exact,winner})",
  {document:{getElementById:id=>dom[id]}});
assert.equal(api.winner([9,9,0,1]),4);
let checked=0;
for(const g of ["206","207"]){
  const raw=new Map();
  for(const h of ["a","b"])for(const site of ["tag","digits","both"])for(let j=0;j<3;j++){
    const trial=JSON.parse(fs.readFileSync(base+"match-"+g+h+"/trial-letter-"+site+"-"+j+".json","utf8"));
    trial.ids.forEach((id,r)=>{
      const base=trial.scores[trial.keys.indexOf("base")][r];
      if(!raw.has(id))raw.set(id,{base});
      assert.deepEqual(raw.get(id).base,base);
      assert.equal(raw.get(id)[site],undefined);
      raw.get(id)[site]=trial.scores[trial.keys.indexOf("live.edit")][r];
    });
  }
  const seen=new Set();
  for(let s=0;s<4;s++){
    const reportSlot=report.groups[g].live[s],ref=reportSlot.patterns;
    const panel=api.pick(g,s,null);
    assert.deepEqual([...panel.margins],reportSlot.mean_margins);
    assert.equal(panel.hits,ref.exact.LR);
    const hist={};
    for(let i=0;i<384;i++){
      const [id,list,labels,options,last]=api.data[g][s].examples[i];
      const peer=id.replace(/\d+$/,k=>String(Number(k)+1));
      assert.equal(labels[s],"ABCD"[s]);
      assert.equal(options[s],list[last?3:0]);
      for(const k of [id,peer]){assert.ok(!seen.has(k));seen.add(k)}
      const a=raw.get(id),b=raw.get(peer);
      const measured=[a.base,a.tag,a.digits,a.both,b.both,b.digits,b.tag,b.base];
      const displayed=api.data[g][s].scores[i];
      assert.deepEqual(Array.from(displayed,z=>[...z]),measured);
      checked+=32;
      const key=measured.map(z=>"ABCD="[api.winner(z)]).join("");
      hist[key]=(hist[key]||0)+1;
    }
    assert.deepEqual(hist,ref.histogram);
    dom.group.value=g;dom.slot.value=s;dom.slot.onchange();
    for(const action of ["hit","miss"]){
      dom[action].onclick();
      assert.equal(api.exact(api.data[g][s].scores[dom.pair.value-1],s),action==="hit");
      assert.ok(dom.case.textContent.includes("flank-"));
      assert.doesNotMatch(dom.cells.innerHTML+dom.detail.innerHTML,/undefined|NaN/);
    }
    dom.average.onclick();
    assert.match(dom.case.textContent,/384쌍/);
  }
  assert.equal(seen.size,3072);
}
console.log(checked,"scores match the original two-way exchanges");
