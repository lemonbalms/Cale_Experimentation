// Execute the self-contained renderer for every selection, without a network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const prefix = path.resolve(__dirname,'../experiments/cale/pivot-palm.');
const doc = fs.readFileSync(prefix+'html','utf8');
const data = JSON.parse(fs.readFileSync(prefix+'json','utf8'));
assert(!doc.includes('__RECORDS__') && !/https?:\/\//i.test(doc));
const nodes = {}, choices = {};
const node = id => nodes[id] ||= {addEventListener(type,fn){assert.equal(type,'change');this.invoke=fn}};
for(const [,id,body] of doc.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 choices[id]=[...body.matchAll(/<option value="(\w+)"/g)].map(m=>m[1]);
 node(id).value=choices[id][0];
}
const source = doc.match(/<script>([\s\S]+)<\/script>/)[1];
vm.runInNewContext(source,{document:{getElementById:node}}, {timeout:2500});
let count=0;
function visit(keys){
 if(keys.length){
  for(const choice of choices[keys[0]]){
   node(keys[0]).value=choice;
   visit(keys.slice(1));
  }
  return;
 }
 const {panel,letter,cue,direct,metric,bank} = Object.fromEntries(Object.keys(choices).map(k=>[k,node(k).value]));
 node('bank').invoke();
 const group = panel+'.'+letter+'.'+cue;
 const expected = data.behavior[group];
 assert.equal((node('bars').innerHTML.match(/class="bar"/g)||[]).length,5);
 assert.equal((node('factors').innerHTML.match(/<tr>/g)||[]).length,5);
 assert.equal((node('banks').innerHTML.match(/<tr /g)||[]).length,5);
 assert.equal((node('banks').innerHTML.match(/class="active"/g)||[]).length,1);
 for (const key of ['before','after']) assert(node('status').innerHTML.includes(expected[direct][key]+' / 384'));
 const loss = expected[direct+'.level.'+bank];
 assert(node('detail').textContent.includes('정답 '+loss.lost+'개를 잃고 '+loss.gained+'개'));
 assert(node('status').innerHTML.includes(metric==='win'?'%p':'로짓'));
 const eligible=Object.entries(data.geometry).filter(([k])=>k.endsWith('.'+cue)).every(([,v])=>v.valid);
 assert.equal(node('quality').hidden,eligible);
 assert.equal(node('status').innerHTML.includes('판정 보류'),!eligible);
 assert(node('shift').textContent.includes('출발점 '));
 for (const el of Object.values(nodes)) assert(!/undefined|NaN|Infinity/.test((el.innerHTML||'')+(el.textContent||'')));
 count++;
}
visit(Object.keys(choices));
assert.equal(count,240);
console.log(count,'verified view settings');
