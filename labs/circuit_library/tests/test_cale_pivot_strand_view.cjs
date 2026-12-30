const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-"+k),"utf8");
const html=read("strand.html"), fake={};
for(const m of html.matchAll(/\sid="([a-z]+)"/g))fake[m[1]]={style:{},addEventListener(k,f){this[k]=f},querySelectorAll(){return Array.from({length:4},()=>({focus(){}}))}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const source=Object.fromEntries(["strand","filament","spine","tandem"].map(name=>[name,JSON.parse(read(name+".json"))]));
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
let n=0;
for(const panel of ["BD","JE","AC"])for(const verb of ["","copy","report"])for(const word of ["","Reply","Answer"])for(const edit of ["15","axis"]){
 const match=name=>Object.entries(source[name].frames).filter(([key])=>{const [p,v,w,q]=key.split(".");return p===panel&&(!verb||verb===v)&&(!word||word===w)&&q==="last"});
 function row(name,k){
  let t=0,c=0,f=0,loss=0;
  const data=match(name);
  for(const [key,frame]of data)for(const ch of panel){
   const x=frame.scores[k][ch];
   t+=x.T;c+=x.wins;
   f+=source[name].frames[key.replace(".last",".first")].scores[k][ch].wins;
   loss+=(frame.scores["native.clean"][ch].diff-x.diff)*(panel[0]===ch?1:-1);
  }
  return [String(t),String(c),String(f),(loss/(data.length*2)).toFixed(2)];
 }
 for(const [k,v]of Object.entries({panel,verb,word,edit}))fake[k].value=v;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.edit.change();
 for(const [id,name,arms]of [
  ["joint","tandem",["native.clean","1","4","5","10","15","5.plus","5.minus"]],
  ["axis","filament",["native.clean","15","axis","rest","constant","subtract"]]]){
  const t=cells(id);
  arms.forEach((k,j)=>assert.deepEqual(t.slice(j*5+1,j*5+5),row(name,k)));
 }
 for(let mask=0;mask<16;mask++)for(let live=0;live<8;live++){
  vm.runInContext("mask="+mask+";live="+live+";render()",context);
  assert.deepEqual(cells("explore").slice(-4),row("strand",mask?String(mask):"native.clean"));
  assert.deepEqual(cells("pathrows").slice(-4),row("spine",live===7?edit:edit+".live"+live));
  assert.ok(!Object.values(fake).some(el=>/undefined|NaN|Infinity/.test(el.innerHTML||"")));
  n++;
 }
}
assert.equal(n,6912);
for(const k of ["switches","paths"])fake[k].click({target:{closest:()=>({dataset:{i:2}})}});
assert.equal(vm.runInContext("mask+live",context),14);
console.log(n,"independent view combinations checked");
