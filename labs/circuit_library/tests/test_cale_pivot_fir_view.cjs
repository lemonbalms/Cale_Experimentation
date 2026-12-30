// Drive all aggregate selections and compare the displayed numbers to the stored report.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-fir."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f},querySelector(){return {focus(){}}}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
const sign=x=>(x>0?"+":"")+String(x).replace("-","−");
let n=0;
for(const group of ["primary","repeat","replay"])for(const host of ["first","last"])for(const donor of ["first","last"])
for(const metric of ["S","C","margin","win"])for(const factor of ["82","pair"]){
 const key=group+"."+host, outcomes=report.behavior[key],v=report.intervals[key],q=host===donor?"self":"other";
 for(const arm of Object.keys(outcomes)){
    for(const [k,o] of Object.entries({group,host,arm,factor,metric,donor}))fake[k].value=o;
    if(n===0)vm.runInContext(html.split("<script>")[1].split("</script>")[0],context);
    else fake.arm.change();
    const r=outcomes[arm];
    assert.deepEqual([...fake.cards.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(x=>x[1]),
       [String(r.clean),String(r.live),String(r.after),sign(r.after-r.live)]);
    const op=[...fake.operands.innerHTML.matchAll(/<strong[^>]*>([^<]+)<\/strong>/g)].map(x=>x[1]);
    const values=[];
    for(const a of ["self","act","up","direct","attention","other"]){
       values.push(fmt(v[a+".82."+q+".P"][0]),fmt(v[a+"."+factor+"."+q+"."+metric][0]*(metric==="win"?100:1)));
    }
    assert.deepEqual(op,values);
    assert.deepEqual([...fake.bars.innerHTML.matchAll(/<b>([^<]+)<\/b>/g)].map(x=>x[1]),
       [0,1,2,3].map(i=>fmt(v["share."+i+".margin"][0])));
    const buttons=[...fake.grid.innerHTML.matchAll(/data-key="(z.m.)"[^>]*>([^<]+)<\/button>/g)];
    assert.equal(buttons.length,16);
    for(const [,k,number] of buttons)assert.equal(number,sign(outcomes[k].after-r.live));
    for(const el of Object.values(fake))assert.doesNotMatch((el.textContent||"")+(el.innerHTML||""),/undefined|NaN|Infinity/);
    n++;
 }
}
fake.grid.click({target:{dataset:{key:"z0m1"}}});
assert.equal(fake.arm.value,"z0m1");
assert.equal(n,2304);
console.log(n,"configurations, native outcomes, path contributions and operand effects verified");
