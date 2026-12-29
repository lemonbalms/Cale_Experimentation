// Compare each displayed count and item with the saved first-token decisions.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const read=name=>fs.readFileSync("experiments/cale/pivot-"+name,"utf8");
const page=read("branches.html"), elements={};
for(const [,id] of page.matchAll(/ id="([a-z]+)"/g)){
    assert(!elements[id]);
    elements[id]={};
}
const e=elements;
e.data.textContent=page.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const panels=JSON.parse(e.data.textContent);
const summaries=[JSON.parse(read("branch.json")),JSON.parse(read("message.json")),JSON.parse(read("sites.json"))];
e.mode.value=e.panel.value=0;
e.prompt.value="A";e.turn.value=1;
vm.runInNewContext(page.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:key=>e[key]}});
const visited=new Set();
let rows=0;
for(let m=0;m<10;m++)for(let j=0;j<2;j++)for(const label of ["A","B"])for(let t=0;t<2;t++){
    const kind=m>=7?2:Number((m>=2&&m<=4)||m===6), group=278+kind*2+j, data=panels[group], ref=summaries[kind].cohorts[group];
    e.mode.value=m;e.panel.value=j;e.prompt.value=label;e.turn.value=t;e.mode.onchange();
    e.prev.onclick();assert.equal(e.number.textContent,"96 / 96");e.next.onclick();
    for(let n=0;n<96;n++){
        const word=data.words[n];
        assert(e.word.innerHTML.includes('class="dest">'+word[(1-t)*3]));
        assert(e.question.textContent.startsWith(group+"번"));
        assert.equal(e.number.textContent,(n+1)+" / 96");
        const row=e.rows.innerHTML.split('<div class="row" data-arm="').slice(1);
        assert(row.length>=9);
        for(const fragment of row){
            const arm=Number(fragment.split('"')[0]);
            const [symbol,delta]=data.prompts[label][t][n][arm];
            const count=ref.scores[label][data.arms[arm]].other[t];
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

for(const [id,word,winner] of [["example","DTQF","D"],["counter","EFBJ","J"]]){
    e[id].onclick();
    assert.equal(e.word.innerHTML.replace(/<[^>]*>/g,""),word);
    assert(e.rows.innerHTML.split('data-arm="8"')[1].split('data-arm="10"')[0].includes(">"+winner+"</span>"));
}
