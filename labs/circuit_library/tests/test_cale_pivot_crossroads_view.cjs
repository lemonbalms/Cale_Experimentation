const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-crossroads.html","utf8");
const ui={};
for (const [,id] of html.matchAll(/id="(\w+)"/g))ui[id]={addEventListener(k,fn){this[k]=fn}};
ui.context.value="0";
ui.source.value="late";
ui.metric.value="near";
const ctx=vm.createContext({document:{getElementById:id=>ui[id]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const {data,fmt}=vm.runInContext("({data,fmt})",ctx);
let count=0;
for(const [i,g] of data.groups.entries())for(const s of ["late","markers"])for(const k of ["near","far","rival"]){
  ui.context.value=String(i);ui.context.change();
  ui.source.value=s;ui.source.change();
  ui.metric.value=k;ui.metric.change();
  assert.equal((ui.fork.innerHTML.match(/class="path /g)||[]).length,5);
  for(const key of ["source","all","allOff","all38","allOff38"])assert.ok(ui.fork.innerHTML.includes(fmt(g[k][s+"."+key][0])));
  for(const key of ["weight6","weight7","weight15"])assert.ok(ui.weights.innerHTML.includes(fmt(g[k][key][1])));
  assert.equal((ui.headchart.innerHTML.match(/class="bar"/g)||[]).length,8);
  assert.equal((ui.events.innerHTML.match(/<tr/g)||[]).length,7);
  assert.equal((ui.writes.innerHTML.match(/<tr/g)||[]).length,3);
  const rows=g.cases.filter(v=>v.source===s);
  assert.equal(ui.example.disabled,rows.length===0);
  assert.equal(rows.length,g.events[s+".source"].reverse);
  if(!rows.length)assert.equal(ui.cases.innerHTML,"");
  for(const [idx,t] of rows.entries()){
    ui.example.value=String(idx);ui.example.change();
    assert.ok(ui.letters.innerHTML.includes("<b>"+t.target+"</b>"));
    assert.equal((ui.cases.innerHTML.match(/<tr/g)||[]).length,7);
    const original=t.winners[0].map((a,j)=>(a>=32&&a<=57?String.fromCharCode(a+33):"#"+a)+(t.ties[0][j]?" 공동":""));
    assert.ok(ui.cases.innerHTML.includes("<td>"+original.join("</td><td>")+"</td>"));
    assert.equal(ui.duel.hidden,!t.duel);
    assert.equal((ui.margins.innerHTML.match(/<tr/g)||[]).length,t.duel?6:0);
    if(t.duel){
      const [n,l,h,r]=t.duel;
      const pred=h.map((v,j)=>v-n[j]+r[j]);
      assert.equal(ui.sign.textContent,pred.every((v,j)=>l[j]*v>0)?"양방향 순서 일치":"합산만으로 설명 불가");
      assert.ok(ui.margins.innerHTML.includes("<td>"+pred.map(fmt).join("</td><td>")+"</td>"));
    }
    count++;
  }
  for(const id of ["writes","fork","events","cases","headchart","weights"])assert.doesNotMatch(ui[id].innerHTML,/undefined|NaN|Infinity/);
}
console.log("PASS 12 comparisons and",count,"case views");
