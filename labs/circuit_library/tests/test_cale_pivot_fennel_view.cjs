// Test all legal settings in a network-free renderer and verify panel membership.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const prefix = process.argv[2] || path.resolve(__dirname, "../experiments/cale/pivot-fennel.");
const html = fs.readFileSync(prefix+"html","utf8");
const report = JSON.parse(fs.readFileSync(prefix+"json","utf8"));
assert(!/https?:\/\/|__DATA__/i.test(html));
const elements = {}, options = {};
const node = id => elements[id] ||= {addEventListener(key,fn){assert.equal(key,"change");this.trigger=fn}};
for(const [,id,body] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 options[id]=[...body.matchAll(/<option [^>]*value="(\w+)"/g)].map(x=>x[1]);
 if(id==="letter") options[id]=[...body.matchAll(/<option>([A-D])<\/option>/g)].map(x=>x[1]);
 node(id).value=options[id][0];
}
vm.runInNewContext(html.match(/<script>([\s\S]+)<\/script>/)[1],{document:{getElementById:node}},{timeout:3000});

const indices = Object.fromEntries(Object.entries(report.trials).map(([tag,trial])=>
 [tag,Object.fromEntries(trial.labels.map((k,i)=>[k,trial.mean[i][0]]))]));
let count=0;
for(const letter of options.letter)for(const cue of options.cue)
for(const word of options.word)for(const panel of options.panel)
for(const edge of options.edge)for(const size of options.size)
for(const metric of options.metric){
 for(const [key,v] of Object.entries({letter,cue,word,panel,edge,size,metric}))node(key).value=v;
 node("size").trigger();
 const tag=("AC".includes(letter)?"AC":"BD")+panel+"."+cue+"."+word;
 const mean=k=>indices[tag][[edge+"_"+size+"_"+k,letter,metric].join(".")];
 const cards=Array.from(node("cards").innerHTML.matchAll(/<strong [^>]*>(.+?)<\/strong>/g),m=>Number(m[1]));
 assert.equal(cards.length,3);
 for(const [i,k] of ["insert","block","delete"].entries())assert(Math.abs(cards[i]-mean(k)*(metric==="strict"?96:1))<.000501);
 for(const [id,n] of [["sweep",6],["effects",8],["bars",6]]){
   const body=node(id).innerHTML;
   assert(!/NaN|Infinity|undefined/.test(body));
   assert.equal(body.split(id!=="bars"?"<tr":'class="bar"').length-1,n);
 }
 assert.equal(node("sweep").innerHTML.split("current").length,2);
 count++;
}
assert.equal(count,1920);
console.log(count,"settings verified");
