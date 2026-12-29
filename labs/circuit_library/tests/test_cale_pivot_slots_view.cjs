// Compare each displayed count and item with the saved first-token decisions.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const read=name=>fs.readFileSync("experiments/cale/pivot-"+name,"utf8");
const page=read("slots.html"), elements={};
for(const [,id] of page.matchAll(/ id="([a-z]+)"/g)){
    assert(!elements[id]);
    elements[id]={};
}
const e=elements;
e.data.textContent=page.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const panels=JSON.parse(e.data.textContent);
const summaries=["pair","fixed","shift"].map(k=>JSON.parse(read(k+".json")));
e.mode.value=e.layout.value=e.panel.value=0;
e.prompt.value="A";e.turn.value=1;
vm.runInNewContext(page.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:key=>e[key]}});
const visited=new Set();
let rows=0;
for(let m=0;m<4;m++)for(let layout=0;layout<(m<2?1:4);layout++)for(let j=0;j<2;j++)for(const label of ["A","B"])for(let t=0;t<2;t++){
    const native=m===1,kind=Math.max(m-1,0),group=284+kind*2+j, data=panels[group], ref=summaries[kind].cohorts[group];
    e.mode.value=m;e.layout.value=layout;e.panel.value=j;e.prompt.value=label;e.turn.value=t;e.mode.onchange();
    assert.equal(e.pairing.hidden,m<2);assert.equal(!e.gate.textContent,data.gate[label][layout]);
    e.prev.onclick();assert.equal(e.number.textContent,"96 / 96");e.next.onclick();
    for(let n=0;n<96;n++){
        const word=data.words[n];
        assert(e.word.innerHTML.includes('class="dest">'+word[(native?t:1-t)*3]));
        assert(e.question.textContent.startsWith(group+"번"));
        assert.equal(e.number.textContent,(n+1)+" / 96");
        const row=e.rows.innerHTML.split('<div class="row" data-arm="').slice(1);
        assert.equal(row.length,[20,13,8,8][m]);
        for(const fragment of row){
            const arm=Number(fragment.split('"')[0]);
            const [[symbol,g],original]=data.prompts[label][t][n][arm],delta=native?original:g;
            const count=ref.scores[label][data.arms[arm]][native?"native":"other"][t];
            assert(fragment.includes("<b>"+count+"</b>"));
            assert(fragment.endsWith(">"+symbol+"</span><span>"+(delta>0?"+":"")+delta.toFixed(3)+"</span></div>"));
            visited.add([group,label,t,n,arm].join("/"));
            rows++;
        }
        e.next.onclick();
    }
}
assert.equal(visited.size,6*2*2*96*32);
console.log(rows,"cells checked,",visited.size,"distinct first-token choices");


for(const [id,word,second] of [["example","AUNO",false],["counter","FSLA",true]]){
    e[id].onclick();
    assert.equal(e.word.innerHTML.replace(/<[^>]*>/g,""),word);
    const hit=k=>e.rows.innerHTML.split('data-arm="'+k+'"')[1].split('data-arm="')[0].includes('class="good"');
    assert(!hit(9));
    assert.equal(hit(10),second);
    assert(hit(11));
}
