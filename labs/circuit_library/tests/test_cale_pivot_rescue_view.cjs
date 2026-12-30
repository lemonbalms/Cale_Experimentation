const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const here="experiments/cale/",html=fs.readFileSync(here+"pivot-rescue.html","utf8");
const read=key=>JSON.parse(fs.readFileSync(here+"pivot-rescue-"+key+".json","utf8")).cohorts;
const paired=read("paired"),challenge=read("challenge");
const el=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
el.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
el.cohort.value=0;el.subset.value="error";el.donor.value=0;el.letters.value=-1;
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:id=>el[id]}});
const arms=["native","clean","edit","control","fixed","control.fixed","no_shared",...Array.from({length:6},(_,j)=>"drop"+(34+j)),"free","control.free","repair","undo"];
let count=0;
for(const [i,name] of ["A","B"].entries()){
  el.cohort.value=i;
  const c=challenge[name];
  for(const kind of ["error","positive","unstable","all"]){
    el.subset.value=kind;el.subset.onchange();
    assert.equal(el.case.innerHTML.match(/<option /g)?.length||0,c.strata[kind].n);
    const cards=Array.from(el.cards.innerHTML.matchAll(/<b>(\d+) \/ (\d+)<\/b>/g),m=>[Number(m[1]),Number(m[2])]);
    assert.deepEqual(cards,["edit","control","free"].map(k=>[c.strata.error.arms[k].all,c.strata.error.n]));
  }
  for(const [j,caseRow] of c.cases.entries()){
    el.case.value=String(j);
    for(let shift=0;shift<3;shift++){
      el.donor.value=shift;el.donor.onchange();
      assert(el.source.textContent.startsWith(caseRow.screen.word.split("").join(" ")));
      const rs=el.outcomes.innerHTML.split("<tr>").slice(1);
      assert.equal(rs.length,17);
      for(const [id,tr] of rs.entries()){
        const cols=Array.from(tr.matchAll(/<td[^>]*>(.*?)<\/td>/g),m=>m[1]);
        const entry=caseRow.arms[arms[id]],winner=entry.winner[shift],gap=entry.lead[shift];
        assert.equal(cols[1],winner===null?"동점":winner>=32&&winner<58?String.fromCharCode(winner+33):"#"+winner);
        assert(Math.abs(+cols[2]-gap)<.000050001);
        assert(Math.abs(+cols[3]-(gap-caseRow.arms.clean.lead[shift]))<.000050001);
        count++;
      }
    }
  }
  for(let k=-1;k<4;k++){
    el.letters.value=k;el.letters.onchange();
    const v=Array.from(el.bars.innerHTML.matchAll(/<b>(.+?)<\/b>/g),m=>Number(m[1]));
    assert.equal(v.length,6);
    const group=["average","ABCD","JKLM","QRST","WXYZ"][k+1];
    v.forEach((a,j)=>assert(Math.abs(a-paired[name].tests[group+".drop"+(34+j)+".up.margin"].mean)<.000050001));
  }
}
assert.equal(count,9792);
console.log("Verified 576 case views, "+count+" rows and 60 layer contrasts.");
