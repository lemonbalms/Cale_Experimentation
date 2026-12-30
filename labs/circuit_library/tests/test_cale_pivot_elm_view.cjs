const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-elm."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
const fmt=x=>x.toFixed(2).replace("-0.00","0.00").replace("-","−");
let n=0;
for(const group of ["AC","AC_BD"])for(const level of ["core","24","36","48"])for(const phrase of ["all",...Object.keys(report.frames)])for(let mask=0;mask<8;mask++){
 for(const [key,value]of Object.entries({group,level,phrase}))fake[key].value=value;
 for(const b of [1,2,4])fake["m"+b].checked=!!(mask&b);
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 else fake.m4.change();
 const frames=phrase==="all"?Object.values(report.frames):[report.frames[phrase]];
 const data=frames.map(x=>x[group].levels[level]);
 const bd=frames.flatMap(x=>[x.BD.cells.B.edit,x.BD.cells.D.edit]);
 const passed=sum(data,x=>x.masks[mask].specific.filter(Boolean).length);
 assert.ok(fake.specific.textContent.includes(passed+" / "+2*frames.length+"개"));
 for(const j of [0,1]){
    const total=key=>sum(data,x=>x.masks[mask][key][j]);
    const correct=sum(frames,x=>sum(x[group].last.wins,w=>w[j]));
    assert.deepEqual(cells("wins").slice(4*j+1,4*j+4),[correct,total("flip"),total("T")].map(String));
    const rows=bd.map(x=>x.paths[j?"live":"held"]);
    assert.deepEqual(cells("bd").slice(4*j+1,4*j+4),[String(sum(rows,x=>x.original)),String(sum(rows,x=>x.restored)),sum(rows,x=>x.strong)+" / "+rows.length]);
    assert.ok(fake.bars.innerHTML.includes("<b>"+fmt(total("gap")/data.length)+"</b>"));
    for(const [i,name]of ["mlp38","attention39","mlp39"].entries()){
        const mean=sum(data,x=>x.writes[name].average[j])/data.length;
        assert.equal(cells("effects")[i*4+1+j],fmt(mean));
    }
 }
 assert.ok(!/undefined|NaN/.test(fake.lead.textContent+fake.stable.textContent+fake.other.textContent));
 n++;
}
assert.equal(n,320);
console.log(n,"views verified");
