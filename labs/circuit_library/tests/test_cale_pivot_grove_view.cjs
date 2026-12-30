const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-grove."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
let n=0;
const fmt2=x=>x.toFixed(2).replace("-0.00","0.00").replace("-","−");
for(const group of ["AC","AC_BD","BD"])for(const level of ["core","36"])for(const path of ["held","live"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"])for(let mask=0;mask<16;mask++){
 for(const [k,v]of Object.entries({group,level,path,phrase}))fake[k].value=v;
 for(const b of [1,2,4,8])fake["m"+b].checked=!!(mask&b);
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.m8.change();
 const frames=Object.entries(report.frames).filter(([k])=>k.split(".")[0]===group&&(phrase==="all"||k.endsWith("."+phrase))).map(x=>x[1]);
 const list=frames.map(x=>x.results[level][path]),len=list.length;
 assert.equal(len,phrase=="all"?4:1);
 const totals=(m,key,j)=>sum(list,x=>x.choices[m][key][j]);
 const fields=[...fake.stats.innerHTML.matchAll(/<strong>(\d+) \/ (\d+)<\/strong>/g)];
 for(const j of [0,1]){
  assert.equal(+fields[j][1],totals(mask,"C",j));
  assert.equal(+fields[j][2],sum(frames,x=>sum(x.last.baseline.wins,y=>y[j])));
 }
 assert.ok(fake.caption.textContent.includes("현재 선택은 "+totals(mask,"T",1)+"회"));
 const names=["whole","value","input","route","shared","gain"];
 for(const [i,k] of names.entries()){
    const blocks=list.map(x=>x.blocks[k]);
    const removed=[0,8,14,13,11,7][i];
    assert.deepEqual(cells("drops").slice(i*5+1,i*5+5),[
       fmt2(sum(blocks,z=>z.drop.gap[1])/len),sum(blocks,z=>z.drop.transitions.restored[1])+" / "+totals(removed,"T",1),
       ...["input","task"].map(key=>sum(blocks,z=>z.criteria.Y[key])+" / "+len)
    ]);
    if(i>=2){
      const x=sum(list,z=>z.order[k].mean[0])/len,y=sum(list,z=>z.order[k].mean[1])/len;
      assert.deepEqual(cells("average").slice((i-2)*4+1,(i-2)*4+4),[x,y,y-x].map(fmt2));
    }
 }
 assert.doesNotMatch(fake.stats.innerHTML,/undefined|NaN|Infinity/);
 n++;
}
assert.equal(n,960);
console.log(n,"views verified");
