// Exercise all panels and every visible intervention against the original scores.
const assert=require("node:assert/strict"), fs=require("node:fs"), vm=require("node:vm");
const load=f=>fs.readFileSync("experiments/cale/"+f,"utf8");
const page=load("locus.html"), elements={};
for(const m of page.matchAll(/ id="([a-z0-9]+)"/g)){
  assert(!elements[m[1]]);
  elements[m[1]]={setAttribute(k,v){this[k]=v}};
}
const e=elements;
e.data.textContent=page.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
assert.deepEqual(data.audit,JSON.parse(load("locus-report.json")));
for(const [id,value] of Object.entries({g:"246",n:1,kind:"erase",slot:"1",mode:"cut",part:"full",rot:""}))e[id].value=value;
assert.deepEqual(data.followup,JSON.parse(load("locus-followup.json")));
for(const [k,v] of Object.entries({input:"0",arm:"write",prior:1,swap:"BADC"}))e[k].value=v;
const context={document:{getElementById:k=>e[k]}};
assert.doesNotMatch(page, /(?:const|let|var)\s+top\s*=/);
Object.defineProperty(context,"top",{value:context,configurable:false});
vm.runInNewContext(page.match(/<script>(.+?)<\/script>/s)[1],context);
const abc="ABCD";
const top=z=>[...abc].filter((_,i)=>z[i]===Math.max(...z)).join("·");
function checkCard(prefix,z,ref){
 assert.equal(e[prefix+"win"].textContent,top(ref)+" → "+top(z));
 const nums=Array.from(e[prefix+"score"].innerHTML.matchAll(/<b>([^<]+)<\/b>/g), m=>Number(m[1]));
 assert.deepEqual(nums,z.map(v=>Number(v.toFixed(3))));
}
let nRaw=0,nWeights=0,nKeys=0;
for(const id of ["246","247"]){
 e.g.value=id;e.g.onchange();
 const a=data.audit.groups[id];
 assert.equal(Array.from(e.tests.innerHTML.matchAll(/<tr/g)).length,104);
 assert.equal(Array.from(e.gates.innerHTML.matchAll(/<tr/g)).length,16);
 assert.equal(Array.from(e.supp.innerHTML.matchAll(/<tr/g)).length,4);
 assert.equal(Array.from(e.additional.innerHTML.matchAll(/<tr/g)).length,16);
 assert.equal(Array.from(e.factorial.innerHTML.matchAll(/<tr/g)).length,2);
 const cases=data.rows[id];
 for(const c of ["a","b"])for(let j=0;j<3;j++){
    const r=JSON.parse(load("locus-"+id+c+"/edit-"+j+".json"));
    for(const [i,row] of r.results.entries()){
      const q=cases[(c==="b"?48:0)+3*i+j];
      assert.deepEqual(q.w,row.weights);
      assert.deepEqual(q.k,row.paths);
      for(const x of Object.values(q.w))nRaw+=4*Object.keys(x).length;
      for(const x of Object.values(q.k))nRaw+=4*Object.keys(x).length;
    }
 }
 for(let i=0;i<96;i++){
    const r=cases[i];e.n.value=i+1;
    for(const [name,conditions] of Object.entries(r.w)){
      if(["swap_all","undo_all"].includes(name))continue;
      const [kind,site]=name.split(".");
      e.kind.value=site?kind:"erase";
      e[site||kind].onclick();
      assert.equal(e.joint.textContent,a.effects[name].joint+" / 96");
      for(const [k,z] of Object.entries(conditions)){
         e.slot.value=k;
         context.weight(cases,a,r,i+1);
         checkCard("",z,r.w.clean[k]);
         const target=r.letters[["u1","1","2"].includes(k)?1:0];
         assert(e.diff.textContent.startsWith("목표 "+target));
         assert.equal(e.count.textContent,cases.filter(item=>top(item.w[name][k])===item.letters[["u1","1","2"].includes(k)?1:0]).length+" / 96");
         nWeights++;
      }
    }
    for(const [mode,d] of Object.entries(r.k)){
        e.mode.value=mode;
        for(const [tag,z] of Object.entries(d)){
          e.part.value=tag.replace(/[+-]$/,"");e.rot.value=tag.slice(e.part.value.length);
          context.keyView(a,r,i+1);
          checkCard("k",z,d.value);
          assert.equal(e.kcount.textContent,a.directions[mode][tag].wins+" / 96");
          assert(e.kdiff.textContent.startsWith("목표 "+r.letters[mode==="pass"?1:0]));
          nKeys++;
        }
    }
 }
}
assert.equal(nRaw,105984);
assert.equal(nWeights,19584);
assert.equal(nKeys,4608);
e.reset.onclick();e.prev.onclick();assert.equal(e.n.value,96);e.next.onclick();assert.equal(e.n.value,1);
e.flip.onclick();
const hit=data.rows["246"][e.n.value-1];
if(data.rows["246"].some(r=>top(r.w.clean["1"])!==top(r.w["erase.all"]["1"])))assert.notEqual(top(hit.w.clean["1"]),top(hit.w["erase.all"]["1"]));
for(const k of ["gain","loss"]){
 e[k].onclick();
 const ns=data.audit.groups["246"].directions.cut.full[k];
 if(ns.length)assert(ns.includes(e.n.value));else assert.match(e.found.textContent,/없습니다/);
}
console.log({nRaw,nWeights,nKeys});
assert.deepEqual(data.pilot.report,readPilot());
function readPilot(){return JSON.parse(load("locus-redirect.json"))}
let redirects=0;
for(let j=0;j<3;j++){
 const raw=JSON.parse(load("locus-250a/redirect-"+j+".json"));
 for(let i=0;i<16;i++){
   const ix=3*i+j,r=raw.rows[i];e.prior.value=ix+1;
   assert.deepEqual(data.pilot.rows[ix],r);
   for(const word of ["BADC","CDAB","DCBA"])for(const arm of ["write","sham1","sham2","restore"]){
     e.swap.value=word;e.arm.value=arm;
     for(const [k,z] of Object.entries(r[word+"."+arm])){
       e.input.value=k;e.input.onchange();checkCard("r",z,r.clean[k]);
       const pair=["AB","AC","AD","BC","BD","CD"][ix%6],a=pair[["1","2","u1"].includes(k)?1:0];
       assert(e.arrow.textContent.includes(a+" → 지정 글자 "+word[abc.indexOf(a)]));
       redirects++;
     }
   }
 }
}
assert.equal(redirects,3456);
console.log({redirects});
