// Cross-check the offline matrix against all raw GPU shards.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const base="experiments/cale/",page=fs.readFileSync(base+"flank.html","utf8");
const elements=Object.fromEntries(Array.from(page.matchAll(/id="([^"]+)"/g),m=>[m[1],{}]));
for(let i=0;i<4;i++)elements["b"+i]={};
for(const [k,v] of Object.entries({site:"both",group:"202",cut:"19",layout:"live",region:"1",order:"1"}))elements[k].value=v;
const script=page.split("<script>")[1].split("</script>")[0].replace("})();","globalThis.api={win,values,data,refresh,item};})();");
const env=vm.createContext({atob,document:{getElementById:k=>elements[k]}});
vm.runInContext(script,env);
const {win,values,data,refresh,item}=env.api;
assert.equal(win([0,0,-1,-3]),4);
let checked=0,shown=0;
for(const [group,v] of Object.entries(data.groups)){
 const ids=new Map(v.rows.map((r,i)=>[r[0],i]));
 assert.equal(ids.size,3072);
 for(const layer of data.cuts){
  const seen=new Set();
  for(const h of ["a","b"])for(let j=0;j<3;j++){
   const raw=JSON.parse(fs.readFileSync(base+"flank-"+group+h+"/trial-"+layer+"-"+j+".json","utf8"));
   const keys=new Map(raw.keys.map((k,i)=>[k,i]));
   for(const [a,id] of raw.ids.entries()){
    const i=ids.get(id);seen.add(i);
    function match(got,key){
     const wanted=raw.scores[keys.get(key)][a];
     for(let k=0;k<4;k++){assert.equal(got[k],wanted[k]);checked++}
    }
    match(values(group,i,layer,"live","same","base"),"base");
    for(const layout of data.layouts)for(const d of ["same","cross"])for(const site of ["tag","digits","both"]){
     const key=d+"."+site+"."+(layout.startsWith("lock")?"lock":"live")+(layout.endsWith("fixed")?".fixed":"");
     match(values(group,i,layer,layout,d,site),key);
    }
    for(const site of ["tag","digits","both"])assert.equal(v.layers[layer].gaps[site][i],raw.logs[Math.floor(a/8)].gap[site][a%8][0])
   }
  }
  assert.equal(seen.size,3072);
  for(const layout of data.layouts)for(const site of ["tag","digits","both"])for(const region of ["0","1"])for(const order of ["0","1"]){
   for(const [k,x] of Object.entries({group,cut:String(layer),layout,region,order,site}))elements[k].value=x;
   refresh();
   const hits=Array.from(elements.grid.innerHTML.matchAll(/>(\d+)\/384</g),m=>+m[1]);
   assert.equal(hits.length,4);
   for(let button=0;button<4;button++){
    elements["b"+button].onclick();
    const idx=new Set();let count=0;
    for(let k=0;k<384;k++){
     const q=item(k);idx.add(q.i);
     assert.equal((q.i%32)>>4,+region);
     assert.equal(q.i&1,+order);
     assert.equal((q.i&4)>>2,button>>1);
     assert.equal((q.j&4)>>2,button&1);
     assert.equal(v.rows[q.i][4],v.rows[q.j][4]);
     assert.equal(q.i^q.j,((button>>1)===(button&1))?3:7);
     assert.equal(q.pick(),q.pick(site));count+=q.pick()===q.gold;
     shown++
    }
    assert.equal(idx.size,384);
    assert.equal(count,hits[button]);
    for(const key of ["donor","rx","back","next","prev"]){
      elements[key].onclick();
      assert.ok(!/undefined|NaN/.test(elements.logits.innerHTML+elements.detail.textContent))
    }
   }
  }
 }
}
console.log({checked,shown});
