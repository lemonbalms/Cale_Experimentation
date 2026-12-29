// Match every table cell to its saved score. Cycle through all eight switches.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const read=name=>fs.readFileSync("experiments/cale/pivot-"+name,"utf8");
const page=read("reads.html"), e={};
for(const [,id] of page.matchAll(/ id="([a-z]+)"/g)){
    assert(!e[id]);
    e[id]={setAttribute(key,value){this[key]=value}};
}
e.data.textContent=page.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const panels=JSON.parse(e.data.textContent);
const refs=["last","windows"].map(k=>JSON.parse(read(k+".json")));
e.phase.value=e.mode.value=e.panel.value=0;
e.prompt.value="A";e.turn.value=1;
vm.runInNewContext(page.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:key=>e[key]}});
const visited=new Set();
const signed=x=>(x>0?"+":"")+x.toFixed(3);
for(let phase=0;phase<2;phase++)for(let j=0;j<2;j++)for(const label of ["A","B"])for(let t=0;t<2;t++){
    const group=290+2*phase+j, data=panels[group], ref=refs[phase].cohorts[group];
    e.phase.value=phase;e.panel.value=j;e.prompt.value=label;e.turn.value=t;e.mode.value=0;e.mode.onchange();
    assert.equal(!e.gate.textContent,ref.gate[label].pass);
    const checks=ref.audit[label][t].layers;
    for(const [layer,norm] of Object.entries(checks)){
        const values=data.cuts[label].map(r=>r[Number(layer)-25][t]);
        assert.equal(values.length,96);
        assert(Math.abs(values.reduce((a,b)=>a+b)/96-norm.mean_cut)<1e-8);
    }
    e.prev.onclick();assert.equal(e.number.textContent,"96 / 96");e.next.onclick();
    for(const key of ["a","b","a","c","a","b","a","c"]){
        e[key].onclick();
        const mask=["a","b","c"].map(id=>Number(e[id]["aria-pressed"]==="true")).join("");
        const hits=ref.scores[label][mask].other[t];
        assert(e.result.textContent.startsWith(mask+"　·　1위 "+data.prompts[label][t][0][16+parseInt(mask,2)][0][0]));
        assert(e.result.textContent.includes("전환 "+hits+"/96"));
        assert(e.rows.innerHTML.includes('class="row chosen" data-arm="'+(16+parseInt(mask,2))+'"'));
    }
    for(let m=0;m<3;m++){
        e.mode.value=m;e.mode.onchange();
        for(let n=0;n<96;n++){
            const word=data.words[n];
            assert(e.word.innerHTML.includes('class="dest">'+word[(1-t)*3]));
            assert(e.question.textContent.startsWith(group+"번"));
            assert.equal(e.number.textContent,(n+1)+" / 96");
            const levels=e.cuts.innerHTML.split('<div class="read">').slice(1);
            assert.equal(levels.length,phase?15:3);
            levels.forEach((v,i)=>assert(v.includes("<b>"+data.cuts[label][n][i][t].toFixed(3)+"</b>")));
            const rows=e.rows.innerHTML.split(/<div class="row(?: chosen)?" data-arm="/).slice(1);
            assert.equal(rows.length,[16,16,4][m]);
            for(const fragment of rows){
                const arm=Number(fragment.split('"')[0]);
                const [[symbol,g],original]=data.prompts[label][t][n][arm],delta=m===2?original:g;
                const count=ref.scores[label][data.arms[arm]][m===2?"native":"other"][t];
                assert(fragment.includes("<b>"+count+"</b>"));
                assert(fragment.endsWith(">"+symbol+"</span><span>"+signed(delta)+"</span></div>"));
                visited.add([group,label,t,n,arm].join("/"));
            }
            e.next.onclick();
        }
    }
}
assert.equal(visited.size,4*2*2*96*32);
e.example.onclick();
assert.equal(e.word.innerHTML.replace(/<[^>]+>/g,""),"KMPE");
assert(e.result.textContent.includes("1위 E"));
const late=e.rows.innerHTML.split('data-arm="15"')[1].split('data-arm="16"')[0];
assert(late.includes('class="good">K</span><span>+1.875'));
console.log(visited.size,"distinct first-token choices and 128 switch configurations verified");
