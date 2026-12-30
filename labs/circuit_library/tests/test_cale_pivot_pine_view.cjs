// Drive all aggregate selections and compare the displayed numbers to the stored report.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-pine."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f},querySelector(){return {focus(){}}}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
let n=0;
const valid={};
for(const [ref,frame] of Object.entries(report.frames)){
 const [panel,,,cue,dose,letter]=ref.split(".");
 const obj=valid[[panel,dose,letter,cue].join(".")]??={};
 for(const [arm,tests] of Object.entries(frame.comparisons))obj[arm]=(obj[arm]||0)+Number(tests.win.valid);
}
for(const [tag,B] of Object.entries(report.behavior)){
 const [panel,dose,letter,cue]=tag.split("."),source=dose+"."+letter;
 for(const [key,r] of Object.entries(B.arms)){
  const [mode,mask,path]=key.split(".");
  for(const [name,value] of Object.entries({panel,source,cue,mode,path}))fake[name].value=value;
  if(!n)vm.runInContext(html.split("<script>")[1].split("</script>")[0],context);
  else fake.panel.change();
  fake.bars.click({target:{dataset:{key:mask}}});
  const cards=[...fake.cards.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(m=>Number(m[1]));
  assert.deepEqual(cards,[B.initial_wins,r.live,r.after,r.new_wins-r.new_losses]);
  const rows=[...fake.bars.innerHTML.matchAll(/aria-pressed="(\w+)" data-key="(\w+)".*?<b>([^<]+)<\/b>/g)];
  assert.equal(rows.length,dose==="pulse"?8:7);
  const I=report.intervals[tag];
  for(const [,active,k,x] of rows){
   assert.equal(active,String(k===mask));
   assert.equal(x,fmt(I[mode+"."+k+"."+path+".margin"][0]));
  }
  assert.ok(fake.quality.textContent.includes("중 "+valid[tag][key]+"개"));
  const results=[...fake.tests.innerHTML.matchAll(/<td>(.*?)<\/td>/g)].map(m=>m[1].includes("미통과")?false:m[1].includes("통과")?true:null);
  assert.deepEqual(results,["margin","win"].flatMap(metric=>[
   report.passed[tag][key][metric][mode==="insert"?"neg":"pos"],
   report.recurrent[source+"."+cue][metric][path].includes(mask)
  ]));
  assert.ok(fake.effects.innerHTML.includes("<strong>"+fmt(I[key+".margin"][0])+"</strong>"));
  assert.ok(fake.effects.innerHTML.includes("<strong>"+(100*I[key+".win"][0]).toFixed(2)+"</strong>"));
  assert.ok(fake.composition.textContent.includes((I.energy[0]*100).toFixed(2)+"%"));
  for(const el of Object.values(fake))assert.doesNotMatch((el.textContent||"")+(el.innerHTML||""),/undefined|NaN|Infinity/);
  n++;
 }
}
assert.equal(n,792);
console.log(n,"selections checked including signs, strict counts, controls and estimates");
