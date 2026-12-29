// Compare each scalar decoded by the offline viewer to its source and test navigation.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const root = "experiments/cale/";
const page = fs.readFileSync(root + "recombine.html", "utf8");
const dom = Object.fromEntries([...page.matchAll(/id="([a-z]+)"/g)].map(m => [m[1], {}]));
dom.data.textContent = page.split('id="data">')[1].split("</script>")[0];
dom.index.value = 1;
dom.layout.value = "live";
const script = page.split("<script>")[1].split("</script>")[0];
const api = vm.runInNewContext(script + "\n({data,read,classify,winner,corners})",
  {atob,document:{getElementById: id=>dom[id]}});
assert.equal(api.winner([5,5,4,-1]),"동점");
let checked=0;
for(const [g,panel] of Object.entries(api.data.groups)){
  assert.ok(["208a","208b","209a","209b"].includes(g));
  const ids=new Map(panel.rows.map((r,i)=>[r[0],i]));
  assert.equal(ids.size,1536);
  for(const mode of api.data.modes){
    const seen=new Set();
    for(let j=0;j<3;j++){
      const src=JSON.parse(fs.readFileSync(root+"recombine-"+g+"/trial-"+mode+"-"+j+".json","utf8"));
      assert.equal(src.seed,panel.seed);
      assert.equal(src.mode,mode);
      for(const [n,id] of src.ids.entries()){
        const i=ids.get(id);
        assert.ok(i!==undefined && !seen.has(i));
        seen.add(i);
        for(const l of api.data.layouts)for(const a of api.data.arms){
          const key=a==="base"?a:"live."+a+(l==="live"?"":".fixed");
          const z=src.scores[src.keys.indexOf(key)][n];
          assert.deepEqual([...api.read(g,l,i,mode,a)],z);
          checked+=4;
        }
      }
    }
    assert.equal(seen.size,1536);
  }
  const passed=[0,0];
  for(const [i,r] of panel.rows.entries()){
    const [,list,letters,options,s,cue]=r;
    assert.equal(options[s],list[cue?3:0]);
    const a=api.classify(g,"live",i);
    assert.equal(a.target,letters[s^1]);
    assert.equal(a.target,panel.rows[a.peer][2][s]);
    assert.equal(new Set([a.original,a.target,...[4,7].map(k=>{
      const r=panel.rows[i^k];return r[2][r[4]];
    })]).size,4);
    if(a.success&&api.classify(g,"fixed",i).success)passed[s>>1]++;
  }
  assert.deepEqual(passed,[panel.counts.left.remaining[5],panel.counts.right.remaining[5]]);
  for(const l of api.data.layouts){
    dom.group.value=g;
    dom.layout.value=l;
    dom.group.onchange();
    const current=()=>api.classify(g,l,dom.index.value-1);
    dom.hit.onclick();assert.ok(current().success);
    dom.miss.onclick();assert.notEqual(current().selected,current().target);
    const j=dom.index.value;
    dom.mirror.onclick();dom.mirror.onclick();assert.equal(dom.index.value,j);
    dom.reverse.onclick();dom.reverse.onclick();assert.equal(dom.index.value,j);
    for(let bin=0;bin<8;bin++){
      dom.slotgrid.onclick({target:{dataset:{bin}}});
      assert.equal(current().s,bin>>1);
      assert.equal(current().original,"ABCD"[(bin>>1)^(bin&1)]);
    }
    assert.doesNotMatch(dom.compare.innerHTML+dom.scores.innerHTML,/undefined|NaN/);
  }
}
console.log(checked,"scores match source files");

// Rebuild both slots from the displayed scores and compare to the Python report.
for (const group of ["208","209"]){
  const halves=["a","b"].map(x=>group+x);
  if (!halves.every(x=>x in api.data.groups)) continue;
  const report=JSON.parse(fs.readFileSync(root+(group==="208"?"corners-208":"corners")+".json","utf8"));
  for(const l of api.data.layouts) for(const s of [0,1]){
    const ref=report.groups[group].layouts[l][s];
    let n=0,joint=0,miss=0,path=0,sum=0;
    const histogram={};
    for(const g of halves){
      dom.group.value=g;
      dom.layout.value=l;
      const rows=api.data.groups[g].rows;
      for(let i=0;i<rows.length;i+=2){
        const v=api.corners(g,l,i);
        if(rows[i][4]>=2){assert.equal(v,null);continue}
        if(rows[i][4]!==s)continue;
        assert.equal(rows[i][2][s],v.c);
        assert.equal(rows[i+1][2][s],v.b);
        assert.deepEqual(api.corners(g,l,i+1).raw,v.raw);
        assert.equal(v.gap,v.margin(v.raw[1])+v.margin(v.raw[2])-v.margin(v.raw[0])-v.margin(v.raw[3]));
        const key=v.w.map(x=>x==="동점"?"=":x).join("");
        histogram[key]=(histogram[key]||0)+1;
        n++;
        joint+=Number(v.joint);
        miss+=Number(v.wrong&&v.joint);
        path+=Number(v.joint&&v.keep.join("")===key&&v.block.join("")===v.c.repeat(2)+v.b.repeat(2));
        sum+=v.gap;
      }
      for(const action of ["joint","single","wrong"]){
        dom[action].onclick();
        assert.ok(api.corners(g,l,dom.index.value-1)[action]);
        assert.match(dom.square.innerHTML,/④ BA/);
        assert.doesNotMatch(dom.square.innerHTML+dom.path.textContent,/undefined|NaN/);
      }
      dom.index.value=rows.findIndex(r=>r[4]>=2)+1;
      dom.index.onchange();
      assert.equal(dom.square.innerHTML,"");
      assert.equal(dom.path.textContent,"");
    }
    assert.equal(n,384);
    assert.deepEqual(histogram,ref.outcomes.edit.histogram);
    assert.equal(joint,ref.outcomes.edit.named.both_needed);
    assert.equal(miss,ref.additive_prediction.joint_disagree);
    assert.equal(path,ref.both_block_keep);
    assert.equal(sum/n,ref.interaction);
    console.log(group,l,s,"pairs",n,"joint",joint,"additive misses in joint",miss,"path",path);
  }
}
