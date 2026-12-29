// Exercise the offline viewer without a browser or network connection.
const fs=require("node:fs"), assert=require("node:assert/strict"), vm=require("node:vm");
const html=fs.readFileSync("experiments/cale/pivot.html","utf8"),e={};
for(const [,id] of html.matchAll(/ id="([a-z]+)"/g)){
  assert(!e[id]);e[id]={};
}
e.data.textContent=html.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
e.group.value="261";e.side.value=0;e.index.value=1;
const context={document:{getElementById:k=>e[k]}};
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],context);
let total=0;
assert.equal(Object.keys(data).length,10);
for(const [key,g] of Object.entries(data)){
  e.group.value=key;e.group.onchange();
  for(let t=0;t<2;t++){
    e.side.value=t;e.side.onchange();
    assert.equal(e.note.className,g.pass?"":"warn");
    e.index.value=1;e.index.onchange();e.prev.onclick();assert.equal(e.index.value,96);
    for(let i=0;i<96;i++){
      e.next.onclick();
      assert.equal(e.index.value,i+1);
      assert(e.label.textContent.endsWith(g.words[i][3-3*t]));
      assert(!e.rows.innerHTML.includes("undefined"));
      const rows=[...e.rows.innerHTML.matchAll(/<\/i><\/span><span>(\d+)<\/span><b class="[^"]*">([^<]+)<\/b><span class="[^"]*">([^<]+)<\/span>/g)];
      assert.equal(rows.length,Object.keys(g.arms).length);
      for(const [idx,z] of Object.values(g.arms).entries()){
        const [v,gap]=z[t][i],r=rows[idx];
        assert.equal(Number(r[1]),z[t].filter(q=>q[1]>0).length);
        assert.equal(r[2],v);
        assert.equal(r[3],(gap>0?"+":"")+gap.toFixed(2));
        total++;
      }
    }
    if(!e.miss.disabled){
      e.miss.onclick();let j=e.index.value-1;
      assert.notEqual(g.arms.clean[t][j][0],g.words[j][3*t]);
    }
  }
}
console.log("Verified",total,"displayed conditions across 10 panels");
