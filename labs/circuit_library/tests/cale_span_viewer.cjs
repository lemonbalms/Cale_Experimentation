// End-to-end, compare the exact A–D scores, slot IDs, filters and offline controls.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const root = "experiments/cale/";
const html = fs.readFileSync(root+"span.html","utf8");
const nodes = Object.fromEntries([...html.matchAll(/id="([a-z]+)"/g)].map(m=>[m[1],{}]));
nodes.cohort.value="211";
nodes.group.scrollIntoView=()=>{};
nodes.filter.dataset={};
nodes.payload.textContent=html.split('id="payload">')[1].split("</script>")[0];
for(const [k,v] of Object.entries({group:"211a",filter:"first",index:1,layout:"live",cut:"j"}))nodes[k].value=v;
const api=vm.runInNewContext(html.split("<script>")[1].split("</script>")[0]+
    "\n({data,read,indices,winner,picked,render})", {atob,document:{getElementById:id=>nodes[id]}});
assert.equal(api.winner([1,2,2,0]),"동점");
assert.equal(api.winner([1,2,3,0]),"C");
assert.deepEqual([...api.picked("lj")].sort((a,b)=>a-b),[-40,-39,-38,-33,-32,-31]);
assert.equal(api.picked("lr").length,32);
assert.equal(api.picked("full").length,40);
const audit=JSON.parse(fs.readFileSync(root+"span-audit.json"));
const result=JSON.parse(fs.readFileSync(root+"span-joint.json"));
const paired=JSON.parse(fs.readFileSync(root+"span-reciprocal.json"));
assert.deepEqual(JSON.parse(JSON.stringify(api.data.gates)),audit.replicated);
let checked=0;
for(const group of ["210","211"]){
  const ref=paired[group==="210"?"discovery":"test"];
  assert.deepEqual(JSON.parse(JSON.stringify(api.data.reciprocal[group])),ref);
  nodes.cohort.value=group;
  nodes.cohort.onchange();
  for(const slot of ["1","2"])for(const cut of ["j","r"]){
    nodes.filter.dataset={slot:String(Number(slot)-1),cut};
    const n=ref.panels[slot].counts[cut].both;
    const rows=["a","b"].map(half=>api.indices(group+half,"live","paired").length);
    assert.equal(rows[0]+rows[1],n);
    if(n){
      nodes.summary.onclick({target:{closest:()=>({dataset:{pair:slot+cut}})}});
      assert.equal(nodes.filter.value,"paired");
      assert.equal(nodes.directions.open,true);
      assert.match(nodes.pairs.innerHTML,/BA에서 J만 원복/);
      assert.equal(nodes.index.max,rows[0]||rows[1]);
    }
  }
  assert.deepEqual(JSON.parse(JSON.stringify(api.data.primary[group])),result[group].panels["1-AB"]);
  for(const half of ["a","b"]){
    const g=group+half, panel=api.data.groups[g];
    const lookup=new Map(panel.rows.map((r,i)=>[r[0],i]));
    assert.equal(lookup.size,1536);
    const seen=new Set();
    for(let j=0;j<3;j++){
      const raw=JSON.parse(fs.readFileSync(root+"span-"+g+"/span-"+j+".json","utf8"));
      assert.equal(raw.seed,panel.seed);
      assert.deepEqual([...api.data.keys],raw.keys);
      for(const [offset,id] of raw.ids.entries()){
        const i=lookup.get(id);
        assert.ok(i!==undefined&&!seen.has(id));
        seen.add(id);
        for(const [a,key] of raw.keys.entries()){
          const arm=key.split(".fixed")[0];
          const layout=key===arm?"live":"fixed";
          assert.deepEqual([...api.read(g,i,arm,layout)],raw.scores[a][offset]);
          checked+=4;
        }
      }
    }
    assert.equal(seen.size,1536);
    for(const [i,row] of panel.rows.entries()){
      assert.equal(row[1][row[5]?3:0],row[3][row[4]]);
      const peer=panel.rows[i^1];
      assert.deepEqual(row[3],peer[3]);
      assert.equal(row[5],peer[5]);
      assert.equal(row[2][0],peer[2][1]);
      assert.deepEqual([...api.read(g,i,"full","live")],[...api.read(g,i^1,"base","live")]);
    }
    nodes.group.value=g;
    for(const layout of ["live","fixed"]){
      nodes.layout.value=layout;
      for(const [filter,size] of Object.entries({first:192,second:192,inverse:384,other:768,all:1536})){
        assert.equal(api.indices(g,layout,filter).length,size);
        nodes.filter.value=filter;
        nodes.filter.onchange();
        assert.equal(nodes.index.max,size);
        nodes.index.value=size;
        nodes.index.onchange();
        assert.ok(nodes.paths.innerHTML.includes("재삽입"));
        assert.ok(nodes.id.textContent.includes(String(panel.seed)));
      }
      for(const cut of ["j","r"]){
        nodes.cut.value=cut;
        nodes.cut.onchange();
        assert.ok(nodes.pathnote.textContent.includes(cut.toUpperCase()));
      }
    }
  }
}
nodes.filter.value="first"; nodes.filter.onchange();
nodes.prev.onclick(); assert.equal(nodes.index.value,1);
nodes.next.onclick(); assert.equal(nodes.index.value,2);
nodes.toggle.onclick({target:{closest:()=>({dataset:{arm:"lr"}})}});
assert.match(nodes.selection.textContent,/32개/);
assert.equal(checked,6144*71*4);
console.log("Verified",checked,"score values and all four offline panels.");
