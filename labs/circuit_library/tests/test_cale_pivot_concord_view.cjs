// Cross-check the three selectors, natural examples and independent repairs.
const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-concord.html","utf8");
const el={};
for(const [,key] of html.matchAll(/id="(\w+)"/g)) el[key]={
  addEventListener(type,fn){this[type]=fn;},setAttribute(name,value){this[name]=value;}
};
for(const [k,v] of Object.entries({panel:0,head:"seven",stage:"live",sample:1,frame:0,metric:"put",scope:"pair"}))el[k].value=v;
const ctx=vm.createContext({document:{getElementById:k=>el[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const d=vm.runInContext("data",ctx);
let m=0,n=0;
function select(k,v){el[k].value=String(v);el[k].change();}
for(const p of [0,1,2]){
 select("panel",p);
 for(const [i,h] of ["seven","six","joint"].entries()){
  select("head",h);
  assert.equal(el.single.textContent,d.examples[p].single[i]+" / 1,536");
  assert.equal(el.cross.textContent,d.examples[p].paired[i]+" / 384");
  for(const t of d.examples[p].samples){
   select("frame",t.frame);select("sample",t.id);
   for(let j=0;j<5;j++){
    el["q"+j].click();
    assert.equal(el["q"+j]["aria-pressed"],"true");
    assert(el.q2.innerHTML.includes(t.word[1]));
    assert.equal((el.chart.innerHTML.match(/class="bar"/g)||[]).length,26);
    assert(!el.chart.innerHTML.includes("NaN"));
    assert(el.read.innerHTML.includes(vm.runInContext("format("+Math.max(...t.scores[j][i])+")",ctx)));
    n++;
   }
  }
  for(const stage of ["fixed","live"]){
   select("stage",stage);
   const out=d.intervention[p][stage][h];
   assert.equal(el.path.textContent,out.gates.path+" / 16");
   assert(el.outcomes.innerHTML.includes(out.events.flip.wins+" / 1,536"));
   assert.equal(el.repairs.innerHTML.match(/<tr>/g).length,4);
   for(const k of ["put","back","whole","gap","margin"]){
    select("metric",k);
    for(const key of ["pair","parts","match"]){
     select("scope",key);
     const gate={pair:"joint",parts:"near",match:"specific"}[key];
     assert(el.conclusion.textContent.includes(d.weights[p][stage].counts[k][gate]+" / 16"));
     assert(!el.weights.innerHTML.includes("undefined"));
     m++;
    }
   }
  }
 }
}
assert.equal(n,540);assert.equal(m,270);
console.log("PASS",n,"input contrasts and",m,"conditional summaries");
