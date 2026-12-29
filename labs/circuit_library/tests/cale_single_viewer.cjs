// Exercise the offline script and verify every embedded score against its matching GPU record.
const fs=require("node:fs"), assert=require("node:assert/strict"), vm=require("node:vm");
const dir="experiments/cale/";
const html=fs.readFileSync(dir+"single.html","utf8");
const nodes=Object.fromEntries([...html.matchAll(/ id="([A-Za-z]+)"/g)].map(m=>[m[1],{selectedIndex:0}]));
nodes.cohort.value="215";
nodes.data.textContent=html.split('id="data">')[1].split('</script>')[0];
const api=vm.runInNewContext(html.split('<script>')[1].split('</script>')[0]+
  "\n({read,raw,measure,winner,groupData:()=>({group,path,peers}),setGroup,render,drawPath})",
  {document:{getElementById:name=>nodes[name]},atob});
assert.equal(api.winner([0,0,2,2]),"동점");
assert.equal(api.winner([2,1,0,-1]),"A");
assert.match(nodes.scores.innerHTML,/29.750/);
assert.match(nodes.question.textContent,/32, 54, 64, 89/);
let verified=0;
function compare(a,b){
  assert.equal(a.length,4); assert.equal(b.length,4);
  for(let k=0;k<4;k++) assert.equal(a[k],b[k]);
  verified+=4;
}
const load=file=>JSON.parse(fs.readFileSync(dir+file,"utf8"));
for(const g of ["214","215"]){
  nodes.cohort.value=g;
  nodes.cohort.onchange();
  const {path,peers,group}=api.groupData();
  assert.equal(path.length,96*5*8*71*4);
  assert.equal(peers.length,96*4*4*4);
  assert.equal(group.lists.length,96);
  for(const part of ["a","b"]){
    const prefix="single-"+g+part+"/";
    const offset=part==="a"?0:48;
    for(let job=0;job<3;job++){
      const trial=load(prefix+"single-"+job+".json");
      const native=load(prefix+"plain-"+job+".json");
      const extra=load(prefix+"companions-"+job+".json");
      assert.equal(trial.keys.join(","),api.raw.keys.join(","));
      assert.equal(trial.ids.length,640);
      for(let bi=0;bi<16;bi++){
        const block=bi*3+job, n=offset+block, page=group.lists[n];
        assert.equal(page.seed,trial.seed);assert.equal(page.block,block);
        assert.equal(extra.blocks[bi],block);
        const grid=extra.scores[bi];
        for(let m=0;m<4;m++){
          for(let j=0;j<8;j++){
            const id=["failure",trial.seed,block,m,Math.floor(j/2),j%2].join("-");
            compare(api.measure(n,m,j),native.scores[id]);
          }
          const refs=[grid[m+"0"][0],grid[m+"3"][0],grid["solo"+m][0],grid.mix[m]];
          for(let k=0;k<4;k++)compare(api.read(peers,(n*4+k)*4+m),refs[k]);
        }
        for(let j=0;j<40;j++){
          const row=bi*40+j, index=(n*40+j)*71;
          const id=["single",trial.seed,block,[0,1,2,3,5][Math.floor(j/8)],Math.floor(j%8/4),Math.floor(j%4/2),j%2].join("-");
          assert.equal(id,trial.ids[row]);assert.deepEqual(native.scores[id],trial.scores[0][row]);
          for(let k=0;k<71;k++)compare(api.read(path,index+k),trial.scores[k][row]);
        }
      }
    }
  }
  for(let j=0;j<8;j++){
    nodes.pair.selectedIndex=j;
    nodes.idx.value=96;
    nodes.idx.onchange();
    nodes.next.onclick();
    assert.equal(nodes.idx.value,1);
    nodes.lost.onclick();
    nodes.kept.onclick();
  }
  nodes.idx.value=1;nodes.idx.onchange();
  for(let form=0;form<5;form++)for(let slot=0;slot<2;slot++)for(let option=0;option<4;option++)for(let fixed=0;fixed<2;fixed++){
    nodes.form.selectedIndex=form;
    nodes.layout.selectedIndex=option;
    nodes.side.selectedIndex=slot;
    nodes.view.selectedIndex=fixed;
    api.drawPath();
    const rendered=[...nodes.pathRows.innerHTML.matchAll(/title="([-0-9.]+)"/g)].map(m=>Number(m[1]));
    assert.equal(rendered.length,52);
    const j=Math.floor(option/2)*4+slot*2+option%2;
    const off=(form*8+j)*71;
    for(const [ix,name] of [[2,"lu"],[3,"lv"]]){
      const k=api.raw.keys.indexOf(name+(fixed?".fixed":""));
      assert.deepEqual(rendered.slice(ix*4,ix*4+4),[...api.read(path,off+k)]);
    }
    const key=api.raw.keys.indexOf(fixed?"b.block.fixed":"b.block");
    assert.deepEqual(rendered.slice(32,36),[...api.read(path,off+key)]);
  }
}
assert.equal(verified,2181120+24576+12288);
console.log("Matched",verified,"scores across all 192 lists, including both path backgrounds and four batch controls.");
