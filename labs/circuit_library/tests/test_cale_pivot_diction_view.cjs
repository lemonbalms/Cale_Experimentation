// Evaluate the offline reader without access to a network or browser.
const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const page=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-diction.html","utf8");
const ui={};
for(const [,id] of page.matchAll(/id="(\w+)"/g)){
  ui[id]={addEventListener(k,f){this[k]=f;},querySelectorAll(){return [];}};
}
for(const [id,v] of Object.entries({cue:"0",panel:"0",context:"0",stage:"live",layer:"35"}))ui[id].value=v;
const ctx=vm.createContext({document:{getElementById:id=>ui[id]}});
vm.runInContext(page.split("<script>")[1].split("</script>")[0],ctx);
const {data,update,compare,group,examples,fmt}=vm.runInContext("({data,update,compare,group,examples,fmt})",ctx);
let tests=0,cases=0;
for(let i=0;i<12;i++){
  ui.panel.value=String(i%3);
  ui.context.value=String(i%4>>1);
  ui.cue.value=String(i%2);
  update();
  const rows=group();
  assert.equal(rows.length,2);
  for (const name of ["live","runner","post","fixed","runnerFixed"])for(const m of data.masks){
    ui.stage.value=name;ui.mask.value=m;compare();
    const avg=k=>rows.reduce((a,r)=>a+r[name].values[k],0)/2;
    assert.ok(ui.steps.innerHTML.includes(fmt(-avg(m+".turn"))));
    assert.ok(ui.words.innerHTML.includes(fmt(avg("positive"))));
    assert.ok(ui.blocks.innerHTML.includes(fmt(rows[1][name].values[m+".back"])));
    assert.equal(ui.blocks.innerHTML.split("</tr>").length,3);
    tests++;
  }
  assert.equal(ui.which.disabled,!examples().length);
  for(const [j,x] of examples().entries()){
    ui.which.value=String(j);ui.which.change();
    assert.ok(ui.sample.textContent.includes(x.word));
    assert.ok(ui.rank.innerHTML.includes(fmt(x.scores.late[1])));
    assert.equal(ui.rank.innerHTML.split("</tr>").length,8);cases++;
  }
  for(const v of Object.values(ui))assert.doesNotMatch((v.textContent||"")+(v.innerHTML||""),/undefined|NaN|Infinity/);
}
for(let k=0;k<36;k++){
  ui.layer.value=String(k);ui.layer.input();
  assert.equal(ui.tracks.innerHTML.split('class="sel"').length,7);
  assert.ok(ui.first.textContent.includes("58번 "+data.positions[58][k][0]+"/4608"));
}
assert.equal(tests,1560);
console.log("OK",tests,"selections,",cases,"cases, 36 layers");
