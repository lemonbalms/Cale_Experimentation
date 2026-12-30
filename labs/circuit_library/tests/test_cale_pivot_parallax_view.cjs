const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-parallax."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={setAttribute(k,v){this[k]=v},addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
let n=0;
for(const [tag,frame] of Object.entries(report.frames)){
 if(!frame.asked)continue;
 const [panel,v,w,cue]=tag.split(".");
 fake.pair.value=panel+"."+cue;
 fake.template.value=v+"."+w;
 for(const dose of ["erase","invert"])for(const mode of ["raw","anchor","bias"]){
  fake.dose.value=dose;fake.mode.value=mode;fake.sample.value="1";
  if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
  for(const [j,ch] of ["B","D"].entries()){
   fake[ch].click();fake.sample.value=String((n%96)+1);fake.sample.input();
   const rec=report.cells[tag+"."+ch].reader[dose][mode];
   const {clean,clamped}=rec.arms[0];
   const output=cells("counts").slice(j*14,j*14+14);
   assert.equal(output[0],ch);
   assert.deepEqual(output.slice(2,5).map(Number),[frame.scores["native.clean"][ch].C,frame.scores["core.7"][ch].T,frame.scores["core.7"][ch].C]);
   assert.deepEqual(output.slice(9).map(Number),[clean.C,clamped.T,clamped.C,clamped.other,clamped.ties]);
   assert.equal((fake.plot.innerHTML.match(/<circle /g)||[]).length,193);
   assert.ok(fake.example.innerHTML.includes('class="hit">'+ch+'</span>'));
   assert.equal(fake[ch]["aria-pressed"],"true");
   const a=cells("details");
   if(mode==="anchor")assert.deepEqual(a.slice(1,5),a.slice(11,15));
   assert.ok(!Object.values(fake).some(e=>/NaN|undefined|Infinity/.test(e.innerHTML||"")));
   n++;
  }
 }
}
assert.equal(n,192);
console.log(n,"matched explorer settings");
