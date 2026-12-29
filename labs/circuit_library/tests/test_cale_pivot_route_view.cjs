// Independent table and switch check against paired scores and local cut magnitudes.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const read=k=>fs.readFileSync("experiments/cale/pivot-"+k,"utf8");
const html=read("route.html"),e={};
for(const [,id] of html.matchAll(/ id="([a-z]+)"/g)){
    assert(!e[id]);
    e[id]={scrollIntoView(){},setAttribute(k,v){this[k]=v},querySelector(){return {focus(){}}}};
}
e.data.textContent=html.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
const data=JSON.parse(e.data.textContent);
const reports=["span","kind","parts"].map(k=>JSON.parse(read(k+".json")));
const signed=x=>(x>0?"+":"")+x.toFixed(3);
e.phase.value=e.panel.value=0;e.prompt.value="A";e.turn.value=1;
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:k=>e[k]}});
const visited=new Set(),ports=["early","a","b","middle"];
const choose=n=>e[n<8?"off":"on"].onclick({target:{closest:()=>({dataset:{mask:n}})}});
for(let p=0;p<3;p++)for(let j=0;j<2;j++)for(const l of "AB")for(let t=0;t<2;t++){
    const group=294+2*p+j, d=data[group], ref=reports[p].cohorts[group];
    e.phase.value=p;e.panel.value=j;e.prompt.value=l;e.turn.value=t;e.phase.onchange();
    const win=k=>ref.scores[l][d.arms[k]].other[t];
    assert.equal(!e.gate.textContent,ref.gate[l].pass);
    assert.equal(e.example.disabled,!ref.joint[l][t].sender_both);
    assert.deepEqual(d.examples[l][t],ref.joint[l][t].indices);
    for (const [key,button,mask] of [["a","commonone",4],["b","commontwo",2]]) {
        const subset=l=>ref.joint[l][t].subsets[key].indices;
        const both=subset("A").filter(i=>subset("B").includes(i));
        assert.deepEqual(d.both[key][t],both);
        assert.equal(e[button].disabled,!both.length);
        if (both.length) {
            e[button].onclick();
            assert(both.includes(+e.jump.value-1));
            assert(e.state.textContent.startsWith(mask.toString(2).padStart(4,"0")));
        }
    }
    for (const n of [53,0,97,1.1,"",96,1]){
        e.jump.value=n;e.jump.onchange();
        assert.equal(e.jump.value,n===1||n===96?n:53);
    }
    choose(15);
    for(let k=0;k<4;k++){
        e[ports[k]].onclick();
        assert(e.state.textContent.startsWith((15^(8>>k)).toString(2).padStart(4,"0")));
        e[ports[k]].onclick();
    }
    for(let i=0;i<96;i++){
        const row=d.prompts[l][t][i],word=d.words[i];
        assert(e.word.innerHTML.includes('class="dest">'+word[(1-t)*3]));
        assert.equal(e.number.textContent,(i+1)+" / 96");
        assert(e.question.textContent.includes(group+"번"));
        const cells=(e.off.innerHTML+e.on.innerHTML).split('<button class="cell" data-mask="').slice(1);
        assert.equal(cells.length,16);
        for(let k=0;k<16;k++){
            const tag=k.toString(2).padStart(4,"0"),id=d.arms.indexOf(tag),cell=cells[k];
            const [symbol,g]=row[id][0];
            assert(cell.startsWith(k+'"'));
            assert(cell.includes("<code>"+tag+"</code>"));
            assert(cell.includes("<b>"+win(id)+"</b>"));
            assert(cell.endsWith(">"+symbol+"</span></button>"));
            choose(k);
            assert.equal(e.choice.textContent,symbol);
            assert.equal(e.count.textContent,win(id)+" / 96");
            assert.equal(e.gap.textContent,signed(g));
            assert.equal(ports.map(port=>+ (e[port]["aria-pressed"]==="true")).join(""),tag);
            visited.add([group,l,t,i,id].join("/"));
        }
        const others=(e.rows.innerHTML+e.repairs.innerHTML).split('<div class="row" data-arm="').slice(1);
        assert.equal(others.length,16);
        for(const piece of others){
            const k=Number(piece.split('"')[0]),[symbol,gap]=row[k][0];
            assert(piece.includes("<b>"+win(k)+"</b>"));
            assert(piece.endsWith(">"+symbol+"</span><span>"+signed(gap)+"</span></div>"));
            visited.add([group,l,t,i,k].join("/"));
        }
        const cuts=e.cuts.innerHTML.split('<div class="matrix">').slice(2);
        assert.equal(cuts.length,8);
        for(let n=0;n<8;n++)assert(cuts[n].includes(d.cuts[l][i][n].map(v=>"<span>"+v[t].toFixed(3)+"</span>").join("")));
        assert.equal(e.proberow.hidden,p!==2);
        if(p===2){
            const probes=e.probes.innerHTML.split('<div class="matrix">').slice(2);
            assert.equal(probes.length,8);
            for(let n=0;n<8;n++)assert(probes[n].includes(d.probes[l][i][n].map(v=>"<span>"+v[t].toFixed(3)+"</span>").join("")));
        }
        if(!e.example.disabled && !i){
            e.example.onclick();
            assert(d.examples[l][t].includes(parseInt(e.number.textContent)-1));
            assert(e.state.textContent.startsWith("0110"));
            while(e.number.textContent!=="1 / 96")e.prev.onclick();
        }
        e.next.onclick();
    }
}
assert.equal(visited.size,73728);
console.log(visited.size,"first-step outcomes,",36864,"individual mask selections and",98304,"local cut distances checked");
