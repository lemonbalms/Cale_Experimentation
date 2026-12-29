// Test every gate in each direction, including paired counts and wraparound.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const html = fs.readFileSync("experiments/cale/pivot-timing.html","utf8");
const elements = {};
for(const [,key] of html.matchAll(/ id="([a-z]+)"/g)){
  assert(!elements[key]);
  elements[key] = {setAttribute(k,v){this[k]=v;}};
}
const e=elements;
e.data.textContent=html.match(/id="data" type="application\/json">(.+?)<\/script>/s)[1];
e.panel.value="271"; e.direction.value="1";
const data=JSON.parse(e.data.textContent);
const ref=JSON.parse(fs.readFileSync("experiments/cale/pivot-timing.json","utf8"));
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:{getElementById:id=>e[id]}});
let previous=7,total=0;
for(const g of ["271","272"])for(const t of [0,1]){
  const z=ref.cohorts[g];
  e.panel.value=g; e.direction.value=t; e.panel.onchange(); e.direction.onchange();
  e.prev.onclick();assert.equal(e.label.textContent,"96 / 96");e.next.onclick();
  for(const bits of [0,1,3,2,6,4,5,7]){
    const k=bits.toString(2).padStart(3,"0");
    for(const [j,id] of ["early","list","tail"].entries()){
      if((previous^bits)&(4>>j)) e[id].onclick();
      assert.equal(e[id]["aria-pressed"],String(k[j]==="1"));
    }
    previous=bits;
    const pair=z.cross_prompt[k];
    assert.equal(e.paired.textContent,"두 문장 모두 성공 "+pair.both[t]+"개　·　A만 "+pair.A_only[t]+"개　·　B만 "+pair.B_only[t]+"개");
    assert.equal([...e.rows.innerHTML.matchAll(/aria-current="true"/g)].length,1);
    for(let row=0;row<96;row++){
      assert.equal(e.label.textContent,(1+row)+" / 96");
      assert.equal(e.word.textContent.split("　").join(""),z.words[row]);
      assert(e.goal.textContent.endsWith(z.words[row][3-3*t]));
      const cards=e.result.innerHTML.match(/<article>.*?<\/article>/g);
      assert.equal(cards.length,2);
      for(const [j,label] of ["A","B"].entries()){
        const [orig,all]=data[g].rows[label][t][row], [win,gap]=all[bits];
        assert(cards[j].includes("원본 "+orig+"　→　선택 <strong>"+win+"</strong>"));
        assert(cards[j].includes("점수 차이 "+(gap>0?"+":"")+gap.toFixed(2)));
        assert(cards[j].includes("목표 도달 "+z.scores[label]["send."+k].other[t]+" / 96"));
        total++;
      }
      e.next.onclick();
    }
  }
}
assert.equal(total,6144);
console.log("Verified",total,"intervention cards and all 32 paired comparisons");
