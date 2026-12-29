/** Exercise the actual in-closure series builders without rendering. The HTML
 * and rendering checks use a separate Chromium process with a real page. */
import fs from 'node:fs'
import vm from 'node:vm'
import assert from 'node:assert/strict'
const [,,path,oracle,script]=process.argv
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'))
const data=read(path),gold=read(oracle)
const js=fs.readFileSync(script||new URL('../../../docs/javascripts/bench-history.js',import.meta.url),'utf8')
const where='  window.addEventListener("resize", onResize);'
assert.equal(js.split(where).length,2)
const box={records:data}
vm.runInNewContext(js.slice(0,js.indexOf(where)) + `
  data=records;
  figMap=new Map(data.figures.map(f=>[f.key,f]));
  SLOTS={18:1,17:2,16:3,15:4,14:5}; OLDEST=13;
  globalThis.probe={state,figMap,figSeries,chain,spliced,DASHBOARD,scopeKeys,
      allOptsForScope,runCounts,sinceOptions,ciExcludesZero,findLocationForKey,COMPANION_TOTAL};
})();`,box)
const api=box.probe
const state=api.state
const pr=i=>data.commits[i]?.pr
const at=n=>data.commits.findIndex(c=>c.pr===n)
const fig=k=>api.figMap.get(k)
const close=(x,y)=>assert.ok(Math.abs(x-y) <= 1e-8*Math.max(1,Math.abs(x),Math.abs(y)),[x,y])
state.since=gold.baseline
assert.equal(pr(state.since),133)
assert.ok(api.sinceOptions().includes(state.since))
state.cpu=Object.entries(api.runCounts()).sort((a,b)=>b[1]-a[1])[0][0]
assert.equal(state.cpu,'EPYC 7763')
assert.equal(state.from,11)
assert.equal(state.mode,'cpu')
assert.equal(state.backfill,false)
let points=0,singles=0,filled=0,earlier=0
for(const f of data.figures){
  const {curve,stop}=gold.chains[f.key]
  const {pts,broken}=api.chain(f,state.since)
  assert.equal(stop,broken)
  assert.equal(pts.length,curve.length+(curve.length?1:0))
  for(let j=0;j<curve.length;j++){
    const [ix,m,l,h]=curve[j],r=pts[j+1]
    assert.equal(r.c,ix)
    assert.equal(r.steps,j+1)
    close(r.m,m);close(r.lo,l);close(r.hi,h)
    points++
  }
  for(const ch of f.changes){
    if(ch.n===1){
      singles++
      if(api.ciExcludesZero(ch))filled++
    }
  }
  assert.ok(api.findLocationForKey(f.key))
  const a=api.figSeries(f,'absolute',{includeEarlier:true})
  assert.equal(a.length,f.lines.filter(l=>l.measured_by>=11).length)
  earlier+=a.filter(x=>x.dashed).length
  for(const s of a){
    assert.equal(s.major,s.line.measured_by)
    assert.equal(s.joined,true)
    assert.equal(s.dashed,s.line.computed)
  }
}
console.log('all 61 metrics reachable, default CPU and harness start checked,',points,'nonbaseline cumulative points incl. upper/lower endpoints matched')
console.log('one-round paired markers (all modes of the harness)',singles,'would be filled',filled,'earlier-model segments from b11',earlier)
const combos=[]
let nested=0
for(const g of api.DASHBOARD){
  for(const s of g.scopes){
    if(g.id==='relative'){
      const keys=api.scopeKeys(s)
      assert.equal(new Set(keys.map(k=>fig(k).kind)).size,1)
      continue
    }
    for(const op of api.allOptsForScope(s)){
      const contract=new Set(op.keys.map(fig).map(f=>[f.unit,f.kind,f.boundary].join('/')))
      if(contract.size!==1){
        assert.equal(op.id,'all_finalise')
        assert.equal(op.keys.join(','),'finalise_cpu,compact_cpu,sort_cpu')
        assert.equal([...contract].join(','),'s/measured/cpu_core,s/measured/cpu_stage_finalise')
        nested++
      }
      combos.push([g.id,s.id,op.id,...contract].join('/'))
    }
  }
}
console.log('groups',api.DASHBOARD.length,'All with one boundary tag',combos.length-nested,'finalise with its two parts',nested,'companions',Object.keys(api.COMPANION_TOTAL).length)
const wall=fig('measured_wall')
state.backfill=true
const bf=api.figSeries(wall,'paired').find(t=>t.backfill)
assert.equal(bf.pts.length,11)
assert.equal(bf.pts.at(-1).c,at(132))
assert.equal(bf.pts.at(-1).ref,true)
assert.ok(bf.pts.every(p=>p.ref||p.vs===at(132)))
assert.ok(api.figSeries(wall,'absolute').some(l=>l.major===11 && l.pts.some(p=>p.c===at(84))))
assert.ok(!api.figSeries(wall,'cumulative')[0].pts.some(p=>p.source==='backfill'))
const initial=api.chain(wall,at(133))
const i=initial.pts[1].c
const noFirst={...wall,changes:wall.changes.filter(x=>x.c!==i)}
assert.equal(api.chain(noFirst,at(133)).pts.length,0)
assert.equal(api.chain(noFirst,at(133)).broken,i)
const noLater={...wall,changes:wall.changes.filter(x=>x.c!==initial.pts[4].c)}
assert.equal(api.chain(noLater,at(133)).pts.length,4)
for(const k of ['release_wall_modelled','finalise_link_7_wall','measured_wall','eta']){
  const f=fig(k)
  const start=api.sinceOptions().filter(b=>api.chain(f,b).pts.length>1).at(-1)
  const x=api.spliced(f,at(133),state.cpu)
  console.log(k,'first eligible baseline allowing at least one step','#'+pr(start),'unpaired splice from #133',x?x.m.toFixed(3)+'% to #'+pr(x.c):'absent')
}
const z=api.chain(fig('measured_cpu'),at(133)).pts
assert.ok(new Set(z.map(p=>data.commits[p.c].benches.at(-1))).size>1)
console.log('10 backfill comparisons plus one reference, absolute inclusion, first missing and later missing step and crossing a major verified')
