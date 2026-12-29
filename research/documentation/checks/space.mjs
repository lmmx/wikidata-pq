/** Exercise the checked-in reader, replacing fetch with a local byte range provider. */
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { pathToFileURL } from "node:url"
import { makeData, neighbours } from "../../../space/data.js"
const folder=resolve(process.argv[2],"sae/output/fixture/publish")
const mod=(name)=>import(pathToFileURL(resolve(process.argv[3],"node_modules",name,"src/index.js")))
const hyparquet=await mod("hyparquet")
const {compressors}=await mod("hyparquet-compressors")
const base="https://fixture.invalid/"
const seen=[]
globalThis.fetch=async (url,init)=>{
  assert(url.startsWith(base))
  const file=url.slice(base.length)
  const body=readFileSync(resolve(folder,file))
  const [,start,last]=/^bytes=(\d*)-(\d+)$/.exec(init.headers.Range)
  const a=start?Number(start):Math.max(0,body.length-Number(last))
  const b=start?Number(last)+1:body.length
  seen.push([file,a,b])
  const res=new Response(body.subarray(a,b),{status:206,headers:{"content-range":"bytes "+a+"-"+(b-1)+"/"+body.length,"content-length":String(b-a)}})
  Object.defineProperty(res,"url",{value:url})
  return res
}
const data=makeData({hyparquet,compressors,base})
const feats=await data.features()
assert.equal(feats.length,64)
assert.equal((await data.search("spectral")).length,0)
assert.equal((await data.search("spectral",{aliases:true}))[0].id,"Q846780")
assert.equal((await data.search("signal subject"))[0].id,"Q846780")
assert.equal((await data.search("thin case"))[0].coded,false)
const [item]=await data.items(["Q846780"])
assert.equal(await data.description(item.id,item.label),"test subject")
assert.equal((await data.classes()).length,2)
const members=await data.members(9001)
assert(members.some(r=>r.id==="Qnull"))
console.log("Observed null numeric P-subject materialised as Qnull by data.members. Prefix, alias, description, classes and nullable code cases passed.")
const prior=seen.length
const a=await neighbours(data,item,{use:j=>feats[j].items<=250000,top:16,limit:Infinity})
assert(a.near.length>40)
const after=seen.length
assert(after>prior)
assert.equal((await neighbours(data,item)).near.length,30)
assert.equal(seen.length,after)
const [other]=await data.items([a.near[0].id])
const vector=new Map(other.features.map((f,i)=>[f,other.weights[i]/other.norm]))
const exact=item.features.reduce((s,f,i)=>s+item.weights[i]/item.norm*(vector.get(f)??0),0)
assert(Math.abs(a.near[0].similarity-exact)<.00005)
console.log("Fixture seed",item.features.length,"selected, candidates",a.near.length,"best",a.near[0].id,"stored",a.near[0].similarity.toFixed(6),"full",exact.toFixed(6))
const little={features:[0,1],weights:[4,3],norm:5,id:"Q1"}
const fake={postings:async(f)=>({length:2,ids:[1,2],units:f?[.6,.6]:[.8,.8],kindsOf:()=>[1]})}
const scores=[]
for (const n of [1,2]){
  const {near}=await neighbours(fake,little,{top:n})
  assert.equal(near.length,1)
  scores.push(near[0].similarity)
}
assert.deepEqual(scores,[.64,1])
const many={...little,features:Array.from({length:20},(_,i)=>i),weights:Array(20).fill(1),norm:Math.sqrt(20)}
assert.equal((await neighbours(fake,many)).seed.length,12)
const chosen=await neighbours(fake,many,{top:16,use:f=>f!==0,limit:Infinity})
assert.equal(chosen.seed.length,16)
assert.equal(chosen.near[0].shared.length,16)
assert(!chosen.seed.map(x=>x[0]).includes(0))
console.log("Full and truncated equal vectors",scores.reverse().join(" / "),"helper limit 12, page override 16. Six files read through",seen.length,"local ranges.")
