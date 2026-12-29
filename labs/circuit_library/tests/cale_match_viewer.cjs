// Decode the shipped offline data, then compare each score with the GPU shards.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const root = "experiments/cale/";
const json = path => JSON.parse(fs.readFileSync(root+path,"utf8"));

async function open(source) {
  const page = fs.readFileSync(source,"utf8");
  const dom = Object.fromEntries(Array.from(page.matchAll(/id="([a-z]+)"/g),m=>[m[1],{}]));
  dom.data.textContent=page.split('id="data">')[1].split("</script>")[0];
  dom.group.value="207";dom.layout.value="live";dom.stage.value="edit";
  const env = vm.createContext({
    atob, Blob, Response, DecompressionStream,
    document:{getElementById:k=>dom[k]??(dom[k]={})}
  });
  const js = page.split("<script>")[1].split("</script>")[0].replace(
    "})();","globalThis.api={read,count,pattern,refresh,doc,win};})();");
  await vm.runInContext(js,env);
  assert.equal(dom.viewer.hidden,false);
  return {dom,...env.api};
}

async function main() {
  const {dom,read,count,pattern,refresh,doc,win}=await open(process.argv[2]??root+"match.html");
  assert.equal(win([2,2,0,0]),4);
  dom.prev.onclick();assert.equal(dom.index.value,3072);
  dom.next.onclick();assert.equal(dom.index.value,1);
  dom.index.value=3099;dom.index.onchange();assert.equal(dom.index.value,3072);
  dom.index.value=20;dom.index.onchange();assert.equal(dom.index.value,20);
  const smoke = Boolean(process.argv[2]);
  const audit = smoke ? null : json("match-audit.json");
  let checked=0,summaries=0;
  for(const [g,group] of Object.entries(doc.groups)){
    const ids=new Map(group.rows.map((r,i)=>[r[0],i]));
    assert.equal(ids.size,3072);
    dom.group.value=g;
    for(const l of doc.layouts){
      dom.layout.value=l;
      for(const stage of ["edit","block","keep"]){
        dom.stage.value=stage;refresh();
        assert.ok(dom.details.innerHTML.includes("원상복구"));
        for(const d of Object.keys(doc.masks))for(const s of doc.sites){
          const mode=d+"-"+s;
          dom[mode].onclick();
          assert.ok(!/undefined|NaN/.test(dom.results.innerHTML+dom.paths.innerHTML));
          if(!smoke)assert.equal(count(g,mode,l,stage),audit.groups[g].layouts[l].modes[mode].arms[stage].rival);
          summaries++;
        }
        const c={partial:0,whole:0,other:0};
        for(let i=0;i<3072;i++)c[pattern(g,l,i,stage)]++;
        if(stage!=="block")for(const k of ["partial","whole"])assert.equal(c[k],group.patterns[l][stage][k]);
        dom.find.onclick();
        if(c.partial)assert.equal(pattern(g,l,dom.index.value-1,stage),"partial");
      }
    }
    if(smoke)continue;
    for(const [d,b] of Object.entries(doc.masks))for(const s of doc.sites){
      const mode=d+"-"+s;
      const seen=new Set();
      for(const half of ["a","b"])for(let j=0;j<3;j++){
        const trial=json("match-"+g+half+"/trial-"+mode+"-"+j+".json");
        assert.deepEqual(new Set(trial.keys),new Set(doc.keys));
        for(const [row,id] of trial.ids.entries()){
          const i=ids.get(id);
          assert.ok(i!==undefined);
          seen.add(i);
          const donorRow=group.rows[i^b];
          assert.equal(group.rows[i][4]===donorRow[4], b===3||b===4);
          for(const [col,key] of trial.keys.entries()){
            const layout=(key.startsWith("lock.")?"lock":"live")+(key.endsWith(".fixed")?"_fixed":"");
            const l=layout==="live_fixed"?"fixed":layout;
            const arm=key==="base"?"base":key.replace(/^(lock|live)\./,"").replace(/\.fixed$/,"");
            const actual=read(g,mode,l,i,arm);
            for(let h=0;h<4;h++){
              assert.equal(actual[h],trial.scores[col][row][h]);
              checked++;
            }
          }
          assert.deepEqual(read(g,mode,"live",i,"donor"),read(g,mode,"live",i^b,"base"));
        }
      }
      assert.equal(seen.size,3072);
    }
  }
  assert.equal(summaries,288);
  if(!smoke)assert.equal(checked,144*53*512*4);
  console.log({smoke,checked,summaries});
}
main().catch(e=>{console.error(e);process.exitCode=1});
