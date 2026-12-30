// Verify every selectable rotation, displayed answer margin and principal angle.
const fs=require("node:fs"), assert=require("node:assert/strict"), vm=require("node:vm");
const root="experiments/cale/", read=f=>fs.readFileSync(root+f,"utf8");
const report=JSON.parse(read("pivot-plane.json"));
const html=read("pivot-plane.html");
const el=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{value:"0"}]));
el.data.textContent=html.split('<script type="application/json" id="data">')[1].split("</script>")[0];
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById:key=>el[key]}});
const set=(key,i)=>{el[key].value=String(i);el[key].onchange()};
const shortcuts=[...el.exceptions.innerHTML.matchAll(/<option value="(\d+)">(\w{5}) · ([^<]+)<\/option>/g)];
assert.equal(shortcuts.length,12);
for(const [,id,word,reason] of shortcuts){
  set("basis",1);
  set("exceptions",id);
  assert.equal(el.basis.value,"0");
  assert.equal(el.exceptions.value,id);
  assert(el.task.textContent.startsWith(word));
  const rows=el.rows.innerHTML.split("<tr>").slice(1);
  const entries=rows.map(row=>Array.from(row.matchAll(/<td[^>]*>(.*?)<\/td>/g),m=>m[1]));
  assert.equal(reason,+entries[0][2]<=0?"원래 단독 정답 아님":entries[1][1]==="동점"?"제거 후 동점":"제거 후 오답");
}
const items=new Map();
for(let job=0;job<3;job++){
  const shard=JSON.parse(read("pivot-378/plane-"+job+".json"));
  for(const row of shard.records)items.set(row.item,row);
}
assert.equal(items.size,384);
let count=0, j=0;
for (const c of Object.values(report.cohorts)) for(const g of Object.values(c)){
  set("panel",j);
  for(const b of [0,1]){
    set("basis",b);
    const bank=b?"induced":"natural";
    const compare=report.geometry[j%2].principal[2*b];
    const labels=Array.from(el.plot.innerHTML.matchAll(/ · ([.0-9]+)°/g),m=>m[1]);
    assert.equal(labels.length,3);
    compare.forEach((x,n)=>assert.equal(labels[n],(Math.acos(Math.min(1,x))*180/Math.PI).toFixed(1)));
    assert(el.values.innerHTML.includes(">"+g.decoded[bank]+"<"));
    for(const [i,s] of g.stems.entries()){
      const rec=items.get(96+96*j+i);
      for(let m=0;m<4;m++){
        set("case",4*i+m);
        const idx=s.order.charCodeAt(m)-65;
        for(let k=1;k<=3;k++){
          set("donor",k-1);
          assert(el.task.textContent.endsWith(s.stem+s.order[(m+k)%4]));
          const rows=el.rows.innerHTML.split("<tr>").slice(1);
          assert.equal(rows.length,7);
          let original;
          [16,b*8,b*8+4,b*8+k,b*8+4+k,16+k,20].forEach((arm,n)=>{
            const fields=Array.from(rows[n].matchAll(/<td[^>]*>(.*?)<\/td>/g),match=>match[1]);
            const source=arm>=16?rec.full:rec.scores;
            const pos=(arm>=16?arm-16:arm)*4+m;
            const [v,u]=source.values[pos],id=source.top[pos][0];
            const gap=source.letters[pos][idx]-(id===idx+32?u:v);
            if(n===0)original=gap;
            assert.equal(fields[1],v===u?"동점":id>=32&&id<58?String.fromCharCode(id+33):"#"+id);
            assert(Math.abs(+fields[2]-gap)<=.00050001);
            assert(Math.abs(+fields[3]-(gap-original))<=.00050001);
            count++;
          });
        }
      }
    }
  }
  j++;
}
assert.equal(count,64512);
console.log("Verified 9,216 view selections and",count,"answer margins.");
