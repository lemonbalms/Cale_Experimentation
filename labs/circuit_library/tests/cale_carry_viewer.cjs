// Validate every displayed logit and every exposure count against the GPU artifacts.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const base="experiments/cale/",readFile=s=>JSON.parse(fs.readFileSync(base+s,"utf8"));
const page=fs.readFileSync(base+"carry.html","utf8"),audit=readFile("carry-audit.json"),endpoint=readFile("carry-endpoint.json");
const elements=Object.fromEntries(Array.from(page.matchAll(/id="([^"]+)"/g),m=>[m[1],{}]));
const fields=["first","second","both","other","keep","block","near","rescue"];
for(const k of fields)elements["k-"+k]={};
for(const [k,v] of Object.entries({group:"205",mode:"moved",layout:"live",metric:"switch"}))elements[k].value=v;
const script=page.split("<script>")[1].split("</script>")[0].replace("})();","globalThis.api={win,read,data,refresh,measure,strict,compareToChange};})();");
const env=vm.createContext({atob,document:{getElementById:k=>elements[k]}});
vm.runInContext(script,env);
const {win,read,data,refresh,measure,strict}=env.api;
assert.equal(win([3,3,1,1]),4);
assert.ok(strict(2,3,3)&&!strict(2,4,2)&&!strict(2,0,2));
let scores=0,effects=0;
for(const [group,v] of Object.entries(data.groups)){
 const byId=new Map(v.rows.map((row,i)=>[row[0],i]));
 assert.equal(byId.size,1536);
 for(const [mode,bit] of Object.entries(data.modes)){
   const seen=new Set();
   for(const half of ["a","b"])for(let job=0;job<3;job++){
     const file=readFile("carry-"+group+half+"/trial-"+mode+"-"+job+".json");
     assert.deepEqual(Array.from(data.keys),file.keys[1]);
     for(const rec of file.records){
       if(!rec.region)continue;
       for(const [j,id] of rec.ids.entries()){
         const i=byId.get(id);seen.add(i);
         const a=v.rows[i^bit],b=v.rows[i^bit^4];
         assert.equal(v.rows[i][4],a[4]);
         assert.equal(a[4],b[4]);
         assert.equal(a[2].slice(2),b[2].slice(2));
         assert.notEqual(a[2].slice(0,2),b[2].slice(0,2));
         for(const [l,key] of data.keys.entries()){
           const fields=key.split("."),layout=fields[0]==="base"?"live":fields[0]+(fields.at(-1)==="fixed"?"_fixed":"");
           const name=key==="base"?"base":fields.slice(1,fields.at(-1)==="fixed"?-1:undefined).join(".");
           const score=read(group,mode,layout,i,name);
           for(let k=0;k<4;k++){
             assert.equal(score[k],rec.scores[l][j][k]);
             scores++
           }
         }
       }
     }
   }
   assert.equal(seen.size,1536);
   for(const layout of data.layouts){
     for(const metric of ["switch","score"]){
       for(const [k,x] of Object.entries({group,mode,layout,metric}))elements[k].value=x;
       refresh();
       const dist=env.api.compareToChange(),ref=endpoint.groups[group].modes[mode].layouts[layout].keep.distances;
       for(const [key,[amount,count]] of Object.entries(dist)){
          assert.ok(Math.abs(amount-(key==="keep"?ref.margin.mean:ref.margin.others[key]))<1e-9);
          assert.equal(count,(key==="keep"?ref.winner.mean:ref.winner.others[key])*1536)
       }
       const actual=measure(),expected=audit.groups[group].modes[mode].layouts[layout].arms;
       for(const k of data.arms){
         assert.equal(actual[k].switch,expected[k].strict);
         assert.ok(Math.abs(actual[k].score-expected[k].score)<1e-9);
         effects+=2
       }
       for(const k of fields){
         elements["k-"+k].onclick();
         elements.focus.onclick();
         assert.ok(!/NaN|undefined/.test(elements.values.innerHTML+elements.matched.innerHTML))
       }
       for(const k of ["prev","next","undo","remain","flip"])elements[k].onclick();
       assert.ok(elements.replay.textContent.includes("정확히"))
     }
   }
 }
}
console.log({scores,effects});
