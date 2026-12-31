// Exercise every selectable wording in the generated offline file.
const fs = require("node:fs"), assert = require("node:assert/strict"), vm = require("node:vm");
const html = fs.readFileSync(process.argv[2] || "experiments/cale/pivot-phrasing.html", "utf8");
const ui = {};
for (const [, id] of html.matchAll(/id="(\w+)"/g)) {
  ui[id] = {scrollIntoView(){},addEventListener(k,f){this[k]=f;},querySelectorAll(){return [];}};
}
Object.entries({panel:"0",cue:"0",effect:"lead",context:"0",which:"0",kind:"swap"}).forEach(([k,v])=>ui[k].value=v);
const ctx = vm.createContext({document:{getElementById:k=>ui[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0], ctx);
const {data,selectFrame,fmt,arrow}=vm.runInContext("({data,selectFrame,fmt,arrow})",ctx);
assert.equal(arrow([2,2]),"±2/8");
assert.equal(arrow([0,0]),"0/8");
let count=0;
for (const [c,t] of data.panels.entries()) for (const q of [0,1]) {
  ui.panel.value=String(c);
  ui.cue.value=String(q);
  for (const effect of ["lead","D","overL","border","loss","recovery"]) {
    ui.effect.value=effect;
    const factor=effect==="loss" || effect==="recovery" ? 100 : 1;
    for (let w=0;w<16;w++) {
      selectFrame(w);
      assert.equal(ui.site.textContent,t.overall.live.gates.late+" / 128");
      assert.equal(ui.frame.innerHTML.replace(/<\/?mark>/g,""),data.frames[w].replace("{}",q?"last":"first"));
      assert.equal(ui.frame.innerHTML.includes("<mark>"),w>1);
      assert.equal(ui.effects.innerHTML.split("</tr>").length,8);
      const edge=t.edges[q][w<2?0:1+Math.floor((w-2)/2)+7*(w%2)];
      assert.ok(ui.compare.textContent.includes(fmt(edge.ci[effect][1]*factor)));
      assert.ok(ui.hits.innerHTML.includes("<td>"+t.codes[w].base.correct+"</td>"));
      assert.ok(ui.outcome.textContent.includes(t.frames[w][q].overlap.both+"건"));
      for (const v of Object.values(ui)) assert.doesNotMatch((v.innerHTML||"")+(v.textContent||""),/NaN|undefined|Infinity/);
      count++;
    }
  }
}
let cases=0;
for (const [c,t] of data.panels.entries()) {
  ui.panel.value=String(c);
  for (const k of ["swap","pairOnly","only61","newLoss","flip"]) {
    ui.kind.value=k;
    ui.kind.change();
    const items=t.cases.filter(e=>e.groups.includes(k));
    assert.equal(ui.caseBody.hidden,items.length===0);
    assert.equal(ui.example.disabled,items.length===0);
    for (const [i,e] of items.entries()) {
      ui.example.value=String(i); ui.example.change();
      assert.ok(ui.casePrompt.textContent.includes(e.text));
      assert.ok(ui.caseRows.innerHTML.includes(fmt(e.scores.late.gap)));
      assert.equal(ui.caseRows.innerHTML.split("</tr>").length,14);
      ui.align.onclick();
      assert.equal(ui.frame.innerHTML.replace(/<\/?mark>/g,""),data.frames[e.word].replace("{}",e.cue?"last":"first"));
      cases++;
    }
  }
}
console.log("Inspected",cases,"case selections");
assert.equal(count,576);
console.log("Verified",count,"wording comparisons");
