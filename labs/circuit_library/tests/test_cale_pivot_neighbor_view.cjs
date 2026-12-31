// Navigate both backgrounds, every intervention and every private example.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2]||"experiments/cale/pivot-neighbor.html","utf8");
const ui={};
for (const [,id] of html.matchAll(/id="(\w+)"/g))ui[id]={
  addEventListener(event,fn){this[event]=fn},querySelector(){return {focus(){}}}
};
ui.context.value="0";ui.category.value="last";
const ctx=vm.createContext({document:{getElementById:k=>ui[k]}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const data=vm.runInContext("data",ctx);
let count=0;
for(const [i,group] of data.groups.entries()){
  ui.context.value=String(i); ui.context.change();
  assert.equal((ui.sites.innerHTML.match(/<tr/g)||[]).length,6);
  for(const k of data.cuts){
    ui.category.value=k.match(/^[a-z]+/)[0];
    ui.category.change();
    ui.choices.click({target:{dataset:{key:k}}});
    assert.match(ui.verdict.innerHTML,new RegExp(">"+group.main.cuts[k].both+" / "));
    for(const [j,c] of group.cases.entries()){
      ui.which.value=String(j);ui.which.change();
      assert.equal((ui.inspect.innerHTML.match(/<tr/g)||[]).length,10);
      assert.ok(ui.inspect.innerHTML.includes("글자 "+c.target));
      for(const col of ["inspect","diagram","values","totals","verdict","sites"])
        assert.doesNotMatch(ui[col].innerHTML,/undefined|NaN|__DATA__|Infinity/);
      count++;
    }
  }
}
assert.equal(count,21*data.groups.reduce((n,g)=>n+g.main.arms.native.asymmetric,0));
console.log("PASS",count,"paired views");
