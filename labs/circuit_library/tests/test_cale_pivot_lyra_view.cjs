const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const read=k=>fs.readFileSync(path.join(__dirname,"../experiments/cale/pivot-lyra."+k),"utf8");
const html=read("html"),report=JSON.parse(read("json")),fake={};
for(const m of html.matchAll(/\sid="([A-Za-z0-9]+)"/g))fake[m[1]]={setAttribute(k,v){this[k]=v},addEventListener(k,f){this[k]=f}};
fake.data.textContent=html.match(/id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fake[k]}});
const cells=k=>[...fake[k].innerHTML.matchAll(/<td>([^<]*)<\/td>/g)].map(m=>m[1]);
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0);
let n=0;
for(const group of ["one","cross"])for(const path of ["live","held"])for(const letter of ["BD","B","D"])for(const phrase of ["all","copy.Reply","copy.Answer","report.Reply","report.Answer"])for(const dose of ["1","2"])for(const pos of ["first","last"]){
 for(const [key,value]of Object.entries({group,path,letter,phrase,dose}))fake[key].value=value;
 if(!n)vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
 fake[pos].click();
 function matched(q){
    return Object.keys(report.cells).filter(k=>{
        const [p,v,w,cue,ch]=k.split(".");
        return cue===q&&p===(group==="one"?q:"cross")&&(phrase==="all"||phrase===v+"."+w)&&letter.includes(ch)
    })
 }
 const chosen=matched(pos),keys=chosen.map(k=>report.cells[k].reader);
 const chart=[...fake.chart.innerHTML.matchAll(/<b>(\d+)<\/b>/g)].map(m=>Number(m[1]));
 const switches=(q,key)=>sum(matched(q),k=>report.frames[k.slice(0,-2)].scores[key+(path==="live"?"":".7")][k.slice(-1)].T);
 const a=switches("last","core"),b=switches("first","core");
 assert.deepEqual(chart,[a,b,a,switches("first","match"),switches("last","match"),b]);
 const rate=x=>x+"/"+keys.length;
 for(const [i,axis]of ["original_axis","protected","held","live"].entries()){
    const v=keys.map(x=>x[axis+"."+dose]);
    const moved=j=>sum(v,x=>x.outcomes[j][path].T);
    assert.deepEqual(cells("weights").slice(i*5+1,i*5+5),[sum(v,x=>x.kept),moved(0),sum(v,x=>x.paths[path].restored),rate(sum(v,x=>x.paths[path].protected))].map(String));
    assert.deepEqual(cells("controls").slice(i*4+1,i*4+4),[(sum(v,x=>x.mean_abs_drift)/keys.length).toFixed(2),moved(1)+" / "+moved(2),rate(sum(v,x=>x.paths[path].strong))]);
 }
 assert.equal(fake[pos]["aria-pressed"],"true");
 assert.ok(!Object.values(fake).some(e=>/NaN|undefined|Infinity/.test(e.innerHTML||"")));
 n++;
}
assert.equal(n,240);
console.log(n,"matched settings");
