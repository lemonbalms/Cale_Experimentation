// Compare all displayed channel and order comparisons to the archived report without a browser.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-juniper."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const cells=k=>Array.from(fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g),m=>m[1]);
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
let checks=0;
for(const [tag,frame] of Object.entries(report.frames))for(const [arm,stat] of Object.entries(frame.arms)){
 const [a,b,pos]=tag.split("."),phrase=a+"."+b,[mode,path]=arm.split(".");
 for(const group of Object.keys(report.selection.sets))for(const state of ["native.clean","pulse"])for (const edit of ["original","protected","half","plus","minus"]){
  for(const [id,v] of Object.entries({phrase,pos,mode,path,group,state,edit}))fake[id].value=v;
  if(!checks)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
  else fake.group.change();
  for(const cue of ["first","last"]){
   const m=report.frames[phrase+"."+cue].arms[arm].estimates;
   assert.equal(fake[cue].textContent,fmt(m[group+".open"].mean));
   if(cue==="last")assert.equal(fake.removal.textContent,fmt(m[group+".remove"].mean));
  }
  assert.ok(fake.jointCount.textContent.includes("중 "+report.posthoc[arm].signed[group].all_16+"개에서"));
  const verdict=report.joint[arm][group].both;
  assert.ok(fake.verdict.textContent.endsWith(verdict?"두 방향 통과":"두 방향 미통과"));
  const bars=Array.from(fake.bars.innerHTML.matchAll(/<b>([^<]*)<\/b>/g),m=>m[1]);
  const required=["open","remove","act","up","interaction"].map(k=>group+"."+k).concat(["product","gate","both"]);
  assert.deepEqual(bars,required.map(k=>fmt(stat.estimates[k].mean)));
  const arr=report.order.frames[tag+"."+state];
  assert.deepEqual(cells("order"),["XC","CX"].flatMap(q=>{
   const row=arr[q][edit];
   return [q,fmt(row.gap),row.wins+" / 96",String(row.losses),String(row.rescues)];
  }));
  for(const v of Object.values(fake))assert.doesNotMatch((v.innerHTML||"")+(v.textContent||""),/undefined|NaN|Infinity/);
  checks++;
 }
}
assert.equal(checks,2880);
console.log(checks,"offline states checked");
