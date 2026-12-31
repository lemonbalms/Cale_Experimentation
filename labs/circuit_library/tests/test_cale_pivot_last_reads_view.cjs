const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||'experiments/cale/pivot-last-reads.html','utf8');
const ui={};
for(const [,id] of html.matchAll(/id="(\w+)"/g)){
 ui[id]={setAttribute(k,v){this[k]=v},addEventListener(k,fn){this[k]=fn}};
}
ui.bg.value='n';ui.context.value='0';ui.metric.value='near';
const ctx=vm.createContext({document:{getElementById:id=>ui[id]}});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],ctx);
const data=vm.runInContext('data',ctx);
let checked=0;
for(const [index,g] of data.groups.entries())for(const bg of ['n','f']) {
 ui.context.value=String(index);ui.context.change();ui.bg.value=bg;ui.bg.change();
 const cases=g.cases.filter(t=>t.which.includes(bg));
 assert.equal(!ui.cases.hidden,cases.length>0);
 for(const metric of ['near','far','rival']){
  ui.metric.value=metric;ui.metric.change();
  for(const [name,[x,y]] of Object.entries(data.routes)){
   ui.pick.value=name;ui.pick.change();
   const item=bg+'.'+name;
   assert.equal(ui.pick.value,name);
   assert.ok(ui.tiles.innerHTML.includes(g.scores[metric][bg][name].toFixed(4)));
   assert.ok(ui.tiles.innerHTML.includes(g.counts[bg][item].new+'쌍'));
   for(let j=0;j<6;j++){
    const bit=1<<j;
    assert.equal(ui['b'+j]['aria-pressed'],String(!!(x&y&bit)));
    assert.equal(ui['s'+j].textContent, (x&bit) ? ((y&bit)?'61 + 62':'61만') : ((y&bit)?'62만':'유지'));
   }
   if(cases.length){
    const n=checked%cases.length;ui.item.value=String(n);ui.item.change();
    const t=cases[n],ix=data.arms.indexOf(item);
    assert.ok(ui.caption.textContent.includes('정답 '+t.target));
    const values=t.winners[ix].map((id,j)=>{
      let z=t.lead[ix][j];
      return (id>=32&&id<=57?String.fromCharCode(id+33):'#'+id)+(t.ties[ix][j]?' 공동':'')+' ('+(z>0?'+':'')+z+')';
    });
    assert.ok(ui.examples.innerHTML.includes("선택</td><td>"+values.join("</td><td>")+"</td>"));
   }
   for(const id of ['weights','tiles','layers','cross','ledger','examples'])assert.doesNotMatch(ui[id].innerHTML,/NaN|undefined|Infinity/);
   ui.invert.click();assert.equal(ui.pick.value,data.mates[name]);checked++;
  }
  ui.none.click();for(let j=0;j<6;j++)ui['b'+j].click();assert.equal(ui.pick.value,'m63');
  ui.layers.click({target:{dataset:{key:'at35_61'}}});assert.equal(ui.pick.value,'at35_61');
 }
}
data.groups[1].cases=[];ui.context.change();assert.ok(ui.item.disabled&&ui.cases.hidden&&!ui.examples.innerHTML);
assert.equal(checked,1032);
console.log("PASS",checked,"combinations and empty cases");
