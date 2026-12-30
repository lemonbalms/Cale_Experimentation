const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-"+k),"utf8");
const html=read("ribbon.html"), fake={};
for(const m of html.matchAll(/\sid="([a-z0-9]+)"/g))fake[m[1]]={style:{},addEventListener(k,f){this[k]=f},querySelectorAll(){return Array.from({length:4},()=>({focus(){}}))}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const source=Object.fromEntries(["ribbon","iris","beacon"].map(name=>[name,JSON.parse(read(name+".json"))]));
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
let n=0;
for(const panel of ["BD","JE","AC"])for(const verb of ["","copy","report"])for(const word of ["","Reply","Answer"])for(const dose of ["erase","invert"]){
 const match=name=>Object.entries(source[name].frames).filter(([key])=>{const [p,v,w,q]=key.split(".");return p===panel&&(!verb||verb===v)&&(!word||word===w)&&q==="last"});
 function row(name,k){
  let t=0,c=0,f=0,loss=0;
  const data=match(name);
  for(const [key,frame]of data)for(const ch of panel){
   const x=frame.scores[k][ch];
   t+=x.T;c+=x.wins;
   f+=source[name].frames[key.replace(".last",".first")].scores[k][ch].wins;
   loss+=x.diff*(panel[0]===ch?1:-1);
  }
  return [String(t),String(c),String(f),(loss/(data.length*2)).toFixed(2)];
 }
 for(const [k,v]of Object.entries({panel,verb,word,dose}))fake[k].value=v;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.dose.change();
 const expected=match("ribbon").length*192;
 for(const [id,name,arm] of [["a1","ribbon","core"],["a2","iris","core.7"],["a3","beacon",dose+".core.7"]])
  assert.equal(fake[id].textContent,row(name,arm)[0]+" / "+expected);
 const directions=cells("directions"), weights=cells("weight");
 for(const [j,k]of ["native.clean","15","axis","core","side","both","core_rest"].entries())
  assert.deepEqual(directions.slice(j*5+1,j*5+5),row("ribbon",k));
 for(const [j,prefix] of ["",dose+".",dose+"_plus.",dose+"_minus.","swap.","restore."].entries()){
  const a=row("beacon",prefix+"native.clean"), b=row("beacon",prefix+"core.7");
  assert.deepEqual(weights.slice(j*5+1,j*5+5),[a[2],a[1],b[0],b[1]]);
 }
 for(let m=0;m<8;m++){
  vm.runInContext("mask="+m+";render()",context);
  const values=row("iris",m?"core."+m:"native.clean");
  assert.deepEqual(cells("mix").slice(-4),values);
  const bars=[...fake.meter.innerHTML.matchAll(/<b>(\d+) \/ (\d+)<\/b>/g)];
  assert.deepEqual(bars.map(x=>x[1]),values.slice(0,3));
  assert.ok(bars.every(x=>Number(x[2])===expected));
  assert.ok(!Object.values(fake).some(el=>/undefined|NaN|Infinity/.test(el.innerHTML||"")));
  n++;
 }
}
assert.equal(n,432);
fake.switches.click({target:{closest:()=>({dataset:{i:2}})}});
assert.equal(vm.runInContext("mask",context),3);
console.log(n,"independent view combinations checked");
