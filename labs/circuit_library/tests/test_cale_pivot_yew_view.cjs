// Drive all aggregate selections and compare the displayed numbers to the stored report.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-yew."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={value:"",addEventListener(k,f){this[k]=f},querySelector(){return {focus(){}}}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:id=>fake[id]}});
const fmt=x=>x.toFixed(3).replace("-0.000","0.000").replace("-","−");
let n=0;

for(const [tag,B] of Object.entries(report.behavior)){
 const [panel,dose,letter,cue]=tag.split(".");
 for(const [key,out] of Object.entries(B)){
    const [mode,mixer]=key.split(".");
    for(const [k,v] of Object.entries({panel,dose,letter,cue,mode,mixer}))fake[k].value=v;
    if(!n)vm.runInContext(html.split("<script>")[1].split("</script>")[0],context);
    else fake.mixer.change();
    const I=report.intervals[tag],A=out.arms;
    const numbers=el=>[...el.innerHTML.matchAll(/<b>(\d+)<\/b>/g)].map(x=>Number(x[1]));
    assert.deepEqual(numbers(fake.cards),[A.both.live,A.add.after,A.both.after,out.changed]);
    assert.deepEqual(numbers(fake.bars),["sum","mlp","add","both"].map(k=>A[k].after));
    const rows=[...fake.rows.innerHTML.matchAll(/<tr class="(.*?)">(.*?)<\/tr>/g)];
    assert.equal(rows.length,4);
    for(const [idx,label] of ["frozen","rms","gate","native"].entries()){
       const k=mode+"."+label,r=B[k];
       assert.equal(rows[idx][1]==="active",label===mixer);
       assert.ok(rows[idx][2].endsWith([r.arms.add.after,r.arms.both.after,r.changed,fmt(I[k+".interaction_abs"][0])].map(x=>"<td>"+x+"</td>").join("")));
    }
    assert.ok(fake.gap.textContent.includes(fmt(I[key+".competition"][0])));
    assert.equal(fake.matchBox.hidden,mode==="insert"||cue==="first");
    const matching=[...fake.matching.innerHTML.matchAll(/<tr>(.*?)<\/tr>/g)];
    for(const [idx,m] of report.matched[panel+"."+dose].entries()){
       assert.ok(matching[idx][1].includes("<td>"+m.n+(m.n<16?"*":"")+"</td>"));
       if(m.n)assert.ok(matching[idx][1].includes((100*m.gap[0]).toFixed(1)+"%p"));
    }
    const p=report.recurrent[[dose,letter,cue].join(".")];
    assert.equal((fake.tests.innerHTML.match(/<strong/g)||[]).length,p.margin.length+p.win.length);
    assert.equal(fake.trace.hidden,mode==="insert"||!out.joint_only);
    for(const el of Object.values(fake))assert.doesNotMatch((el.textContent||"")+(el.innerHTML||""),/undefined|NaN|Infinity/);
    n++;
 }
}
assert.equal(n,192);
console.log(n,"settings checked against ranks, agreement, matching and readout effects");
