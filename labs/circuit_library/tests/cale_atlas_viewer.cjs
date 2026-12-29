// Compare the offline viewer with each shard, including every incomplete path.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const root="experiments/cale/";
const read=file=>JSON.parse(fs.readFileSync(root+file,"utf8"));
const html=fs.readFileSync(root+"atlas.html","utf8");
const audit=read("atlas-report.json");
const e=Object.fromEntries([...html.matchAll(/ id="([A-Za-z]+)"/g)].map(v=>[v[1],{}]));
e.data.textContent=html.match(/<script id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
assert.deepEqual(data.decisions,audit.decisions);
e.edge.value="BC";
assert.equal(data.rows.length,192);
e.group.value="225";e.mode.value="direct";e.number.value=1;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>e[id]}});
function winner(scores){
  const order=[0,1,2,3].sort((a,b)=>scores[b]-scores[a]);
  return scores[order[0]]===scores[order[1]]?"tie":"ABCD"[order[0]];
}
function numbers(el){
  return [...el.innerHTML.matchAll(/<td class="(?:best)?">([^<]+)<\/td>/g)].map(m=>Number(m[1]));
}
for(const edge of ["BC","BD","CD"]){
 e.edge.value=edge;e.edge.onchange();
 assert(e.metrics.textContent.includes(data.vectors[edge].cosine.toFixed(3)));
 assert(!e.plot.innerHTML.includes("NaN"));
}
let count=0;
for(const g of ["225","226"]){
  e.group.value=g;
  for(const mode of ["direct","star"]){
    e.mode.value=mode;
    const prefix=mode+".";
    const ids=Array.from({length:96},(_,i)=>i).filter(i=>mode==="direct"||i%6>=3);
    let joint=0;
    for(const [pos,k] of ids.entries()){
      const n=k+(g==="225"?0:96),r=data.rows[n];
      const file="atlas-"+g+(k<48?"a":"b")+"/edit-"+(k%3)+".json";
      const source=read(file),row=source.results[Math.floor((k%48)/3)],z=row.scores;
      assert.equal(r.group,g);assert.equal(r.index,k%48);assert.equal(r.seed,source.seed);
      assert.deepEqual(z,r.scores);assert.equal(r.number,k+1);
      assert.equal(r.recipient.letters,r.donor.letters);
      assert(!r.recipient.options.some(x=>r.donor.options.includes(x)));
      e.number.value=pos+1;e.number.onchange();
      assert(e.to.innerHTML.includes(r.recipient.question));
      assert(e.from.innerHTML.includes(r.donor.question));
      assert.deepEqual(numbers(e.full),Object.values(z).flat());
      assert.deepEqual(numbers(e.compare),["l","paired","direct.add","star.add",prefix+"minus",prefix+"wrong",prefix+"rot0",prefix+"rot1"].filter(key=>key in z).flatMap(name=>z[name]));
      if(mode==="direct")count+=numbers(e.full).length;
      const answers=["l",prefix+"add",prefix+"u.block",prefix+"u.keep"].map(name=>winner(z[name])).join("");
      const ok=answers===r.recipient.letters.slice(0,2).repeat(2);
      assert.equal(ok,!e.cards.innerHTML.includes("예상과 다름"));
      joint+=Number(ok);
    }
    assert.equal(joint,audit.groups[g][mode].joint.all_four);
    assert(e.bars.innerHTML.endsWith("<b>"+joint+"/"+ids.length+"</b></div>"));
    assert.equal(e.miss.disabled,joint===ids.length);
    if(joint!==ids.length){e.miss.onclick();assert(e.cards.innerHTML.includes("예상과 다름"))}
    e.number.value=0;e.number.onchange();assert.equal(e.number.value,1);
    e.next.onclick();assert.equal(e.number.value,2);e.prev.onclick();assert.equal(e.number.value,1);
  }
}
console.log("Verified 192 pairs, 288 displays and",count,"scores");
