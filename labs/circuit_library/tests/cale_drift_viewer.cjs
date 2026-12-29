// Check every displayed intervention and all 40 bits against the signed study inputs.
const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const root="experiments/cale/";
const html=fs.readFileSync(root+"drift.html","utf8");
const nodes=Object.fromEntries([...html.matchAll(/ id="([a-zA-Z]+)"/g)].map(m=>[m[1],{value:""}]));
nodes.cut.value="3";nodes.side.value="a";nodes.ref.value="1";
nodes.data.textContent=html.split('id="data">')[1].split('</script>')[0];
const api=vm.runInNewContext(html.split("<script>")[1].split("</script>")[0]+
  "\n({data,groups,compare,winner,select,keys,current:()=>index})",{document:{getElementById:k=>nodes[k]}});
assert.equal(api.winner([1,1,0,1]),"ABD");
assert.equal(api.data.length,192);
assert.equal(api.keys.length,7);
let count=0,bits=0;
for(const cohort of ["214","215"])for(const part of ["a","b"])for(let j=0;j<3;j++){
  const path="single-"+cohort+part+"/";
  const source=JSON.parse(fs.readFileSync(root+path+"drift-"+j+".json"));
  const peer=JSON.parse(fs.readFileSync(root+path+"companions-"+j+".json"));
  source.results.forEach((record,k)=>{
    const block=source.blocks[k],n=(cohort==="215"?96:0)+(part==="b"?48:0)+block;
    const row=api.data[n];
    assert.equal(row.block,block);
    assert.equal(row.seed,source.seed);
    assert.equal(row.labels.slice(0,2),"BD");
    api.select(n);
    assert.equal(nodes.raw.href,path+"drift-"+j+".json");
    for(const x of ["0","3"]){
      const item=record[x];
      assert.deepEqual(JSON.parse(JSON.stringify(row[x].solo)),peer.scores[k]["solo"+x][0]);
      assert.deepEqual(JSON.parse(JSON.stringify(row[x].loads)),item.loads);
      for(const [probe,val] of Object.entries(row[x].stats)){
        assert.deepEqual(Array.from(val),item.trace[probe]);
      }
      for(const s of ["a","b"])for(const mode of api.keys){
        const other=s==="a"?"b":"a",base=item.scores[s],opposite=item.scores[other];
        for(let ref=0;ref<3;ref++){
          const read=api.compare(row,x,s,mode,ref);
          const mask=BigInt(item.different[s][mode][ref]);
          assert.deepEqual(Array.from(read.value),base[mode]);
          assert.deepEqual(Array.from(read.base),[base.native,opposite.native,opposite[mode]][ref]);
          for(let i=0;i<40;i++)assert.equal(read.match[i],(mask&(1n<<BigInt(i)))===0n);
          bits+=40;
        }
        count+=4;
      }
    }
  });
}
nodes.arm.value="alone";nodes.arm.onchange();assert.equal(nodes.ref.value,"2");
nodes.side.value="b";nodes.side.onchange();assert.match(nodes.scores.innerHTML,/상대 조건/);
nodes.cut.value="0";nodes.cut.onchange();nodes.nextChange.onclick();
const v=api.data[api.current()]["0"].scores;
assert.notEqual(api.winner(v.a.native),api.winner(v.b.native));
nodes.next.onclick();nodes.prev.onclick();
assert.equal(count,21504);assert.equal(bits,645120);
for(const g of ["217","218"]){
  nodes.study.value=g; nodes.study.onchange();
  assert.equal(api.groups[g].length,96);
  assert.equal(nodes.details.hidden,true);
  assert.equal(nodes.cut.disabled,g==="218");
  for(const part of ["a","b"])for(let j=0;j<3;j++){
    const file="loads-"+g+part+"/loads-"+j+".json";
    const raw=JSON.parse(fs.readFileSync(root+file));
    raw.results.forEach((rec,k)=>{
      const n=raw.blocks[k]+(part==="b"?48:0);
      const row=api.groups[g][n];
      assert.equal(row.seed,raw.seed);
      assert.equal(row.block,raw.blocks[k]);
      for(const [x,r] of Object.entries(rec)){
        nodes.cut.value=x;
        api.select(n);
        assert.equal(nodes.raw.href,file);
        assert.match(nodes.gold.textContent,new RegExp(row.answer));
        assert.deepEqual(Array.from(row[x].loads),r.loads);
        for(let i=0;i<2;i++)for(const m of Object.keys(r.scores[i])){
          for(let ref=0;ref<3;ref++){
            const got=api.compare(row,x,"ab"[i],m,ref);
            assert.deepEqual(Array.from(got.value),r.scores[i][m]);
            assert.deepEqual(Array.from(got.base),[r.scores[i].native,r.scores[1-i].native,r.scores[1-i][m]][ref]);
            const mask=BigInt(r.different[i][m][ref]);
            for(let z=0;z<40;z++)assert.equal(got.match[z],(mask&(1n<<BigInt(z)))===0n);
            bits+=40;
          }
          count+=4;
        }
      }
    });
  }
}
nodes.study.value="216";nodes.study.onchange();
assert.equal(nodes.details.hidden,false);
assert.equal(count,33024);assert.equal(bits,990720);
console.log("Verified",count,"scores and",bits,"layer comparisons across 192 reused and 192 independent lists.");
