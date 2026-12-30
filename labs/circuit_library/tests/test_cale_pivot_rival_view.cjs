const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("experiments/cale/pivot-rival.html","utf8");
const nodes=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
nodes.data.textContent=html.split('type="application/json">')[1].split("</script>")[0];
const data=JSON.parse(nodes.data.textContent);
nodes.study.value="2";nodes.panel.value="0";
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:id=>nodes[id]}});
let checked=0;
for (let s=0;s<3;s++)for(let p=0;p<2;p++){
  const items=data[s].slice(p*96,p*96+96);
  nodes.study.value=String(s);nodes.panel.value=String(p);nodes.prefix.value="0";nodes.panel.onchange();
  assert(nodes.prev.disabled);
  for(let i=0;i<=96;i++){
    assert.equal(Number(nodes.prefix.value),i);
    const expected=i?items[i-1][1]:items[0][1].map((_,j)=>items.reduce((v,a)=>v+a[1][j],0)/96);
    if(i)assert.equal(nodes.words.textContent,items[i-1][0].join("  "));
    const bars=Array.from(nodes.chart.innerHTML.matchAll(/<b>(.+?)<\/b>/g),m=>m[1]);
    assert.deepEqual(bars,expected.map(x=>Math.abs(x)<1e-12?"0.000":x.toFixed(Math.abs(x)<.001?4:3)));
    assert(!bars.includes("-0.0000"));
    assert(!/NaN|undefined|Infinity/.test(nodes.chart.innerHTML));
    checked+=bars.length;
    nodes.next.onclick();
  }
  assert(nodes.next.disabled);nodes.prev.onclick();assert.equal(nodes.prefix.value,"95");
}
assert.equal(checked,3880);
console.log("Verified 582 views and",checked,"displayed values.");
