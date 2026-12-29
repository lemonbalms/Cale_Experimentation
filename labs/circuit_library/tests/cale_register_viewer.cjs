// Test the rendered network against a separate queue traversal, including cuts.
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const html=fs.readFileSync("experiments/cale/register.html","utf8"),dom={};
for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
 dom[id]={selectedIndex:0,addEventListener(type,cb){this.act=cb;}};
}
const ctx=vm.createContext({document:{getElementById:id=>dom[id]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const run=vm.runInContext("run",ctx),edges=structuredClone(vm.runInContext("m.edges",ctx));
const expected=(x,s,k)=>{
 const distance=[4,4,4,4],q=[s];
 distance[s]=0;
 while(q.length){
  const u=q.shift();
  for(const [i,[a,b]] of edges.entries())if(x[i]&&i!==k&&a===u&&distance[b]===4){
   distance[b]=distance[a]+1;
   q.push(b);
  }
 }
 return [0,1,2,3].map(t=>distance.map(n=>Number(n<=t)));
};
let tests=0;
for(let mask=0;mask<4096;mask++)for(let s=0;s<4;s++){
 const x=edges.map((_,i)=>(mask>>i)&1);
 for(let k=-1;k<12;k++){
  const trace=run(x,s,k).states;
  assert.equal(trace.join(";"),expected(x,s,k).join(";"));tests++;
 }
}
assert.ok(dom.verdict.textContent.includes("C, D"));
dom.bypass.act();assert.ok(!dom.verdict.textContent.includes("C, D"));
dom.cut.selectedIndex=0;dom.cut.act();assert.ok(dom.verdict.textContent.includes("복원"));
dom.reset.act();
for(const t of [0,1,2,3]){
 dom.steps.act({target:{dataset:{t:String(t)}}});
 assert.ok(dom.verdict.textContent.startsWith(t+"회"));
}
dom.edges.act({target:{dataset:{k:String(edges.findIndex(([a,b])=>a===1&&b===2))}}});
assert.ok(dom.verdict.textContent.includes("같습니다"));
console.log("Verified complete BFS traces in the HTML",tests);
