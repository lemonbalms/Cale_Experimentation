// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = path.resolve(__dirname, "../experiments/cale/pivot-teak.");
const html = fs.readFileSync(prefix+"html","utf8");
const report = JSON.parse(fs.readFileSync(prefix+"json","utf8"));
assert(!/https?:\/\/|__DATA__/i.test(html));
const elements = {}, options = {};
const node = id => elements[id] ||= {addEventListener(key,fn){assert.equal(key,"change");this.trigger=fn}};
for(const [,id,body] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 options[id]=[...body.matchAll(/<option [^>]*value="(\w+)"/g)].map(x=>x[1]);
 node(id).value=options[id][0];
}
vm.runInNewContext(html.match(/<script>([\s\S]+)<\/script>/)[1],{document:{getElementById:node}},{timeout:3000});
let count=0;
function visit(keys){
 if(keys.length){
  for(const choice of options[keys[0]]){
    node(keys[0]).value=choice;
    visit(keys.slice(1));
  }
  return;
 }
 const {cue,letter,bg,set,mode,metric}=Object.fromEntries(Object.keys(options).map(k=>[k,node(k).value]));
 const pair="AC".includes(letter)?"AC":"BD";
 if(bg==="axis" && (pair!=="AC" || cue==="first"))return;
 node("set").trigger();
 assert.equal(node("axis").disabled,pair!=="AC" || cue==="first");
 const tag=[letter,cue,bg].join(".");
 const group=pair+"1."+tag;
 const first=report.behavior[group][set+"."+mode+".level"];
 const text=node("wins").innerHTML;
 assert(text.includes("<td>"+first.before+"</td><td>"+first.lost+"</td><td>"+first.gained+"</td><td>"+first.after+"</td>"));
 assert(node("chosen").textContent.includes(report.selected[set].join(", ")));
 assert(node("units").textContent.includes(metric==="win"?"%p":"로짓"));
 assert.equal((node("effects").innerHTML.match(/<tr /g)||[]).length,7);
 assert.equal((node("transfer").innerHTML.match(/<tr /g)||[]).length,bg==="axis"?2:4);
 assert.equal((node("shifts").innerHTML.match(/class="bar"/g)||[]).length,6);
 const block=report.repeated[tag][metric];
 if(block.pos.includes(set+".block"))assert(node("path").innerHTML.includes("곱 마지막 복원</b><small>양의 효과</small>"));
 for(const x of Object.values(elements))assert(!/NaN|Infinity|undefined/.test((x.innerHTML||"")+(x.textContent||"")));
 count++;
}
visit(Object.keys(options));
assert.equal(count,432);
node("bg").value="axis";
node("letter").value="B";
node("letter").trigger();
assert.equal(node("bg").value,"native");
console.log(count,"verified view settings");
if(fs.existsSync(prefix.slice(0,-1)+"-precision.json")){
 const check=JSON.parse(fs.readFileSync(prefix.slice(0,-1)+"-precision.json","utf8"));
 if(check.original){
  assert.equal(node("replay").hidden,false);
  assert.equal((node("precision").innerHTML.match(/<tr>/g)||[]).length,6);
  const raw=[...node("precision").innerHTML.matchAll(/<td class="[^"]*">(\d+)<\/td>/g)].map(v=>+v[1]);
  assert.deepEqual(raw,["cpu","cuda","rows","front","columns","original"].flatMap(key=>["act","up","mid","output"].map(name=>check[key].overall[name].exact)));
 }
}
