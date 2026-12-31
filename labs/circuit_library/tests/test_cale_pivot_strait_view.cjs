// Check the displayed numbers against each of the recorded cell and panel values.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-strait.html","utf8");
const e={};
for(const [,k] of html.matchAll(/id="(\w+)"/g)) e[k]={
  addEventListener(type,cb){this[type]=cb},
  querySelector(){return {focus(){}}}
};
const ctx=vm.createContext({document:{getElementById:k=>e[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data=JSON.parse(JSON.stringify(vm.runInContext("data",ctx)));
const fmt=x=>Math.abs(x)<.0005?"0.000":x.toFixed(3);
let n=0;
for(const c of [0,1,2]) for(const r of ["live","fixed","pre","post"]) for(const h of ["6","7"]) for(const role of ["key","value","both"]){
  for(const [k,v] of Object.entries({context:c,stage:r,head:h,role})){
    e[k].value=String(v);e[k].change();
  }
  const s=data[c][r][h];
  assert.equal(e.count.textContent,s.verdict.reversal+" / 16");
  assert.equal(e.before.textContent,fmt(s.effects.wholeBefore[1]));
  assert.equal(e.after.textContent,fmt(s.effects.wholeAfter[1]));
  assert.equal(e.roles.innerHTML.match(/<tr>/g).length,role==="both"?4:6);
  assert(e.match.textContent.includes(s.verdict[role+".matched"]+"/16"));
  assert.equal(e.answerSection.hidden,!s.answers);
  if(s.answers)assert(e.answers.textContent.includes("잃은 답은 "+s.answers[1].lost+"개"));
  else assert.equal(e.loss.innerHTML,"");
  const buttons=Array.from(e.matrix.innerHTML.matchAll(/data-site="([a-z.]+)"/g),x=>x[1]);
  assert.equal(new Set(buttons).size,16);
  for(const site of buttons){
    e.matrix.click({target:{closest:()=>({dataset:{site}})}});
    assert(e.matrix.innerHTML.includes('aria-pressed="true" data-site="'+site+'"'));
    for(const [i,cell] of s.cells.entries()){
      e.cell.value=String(i);e.cell.change();
      const k="map."+site;
      assert(e.detail.textContent.includes("평균 "+fmt(s.effects[k][1])+" / 선택 조건 "+fmt(cell.effects[k])));
      assert(e.detail.textContent.endsWith(data[c].cells[i].eligible?"적격":"미달"));
      n++;
    }
  }
}
assert.equal(n,18432);
console.log("PASS",n,"offline selections");
