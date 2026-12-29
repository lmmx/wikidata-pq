import {makeData} from "../../../space/data.js"
import {readFileSync} from "node:fs"
import {resolve} from "node:path"
import {pathToFileURL} from "node:url"
import assert from "node:assert/strict"
const mod=(name)=>import(pathToFileURL(resolve(process.argv[3],"node_modules",name,"src/index.js")))
const hyparquet=await mod("hyparquet")
const {compressors}=await mod("hyparquet-compressors")
const base='https://fixture.invalid/'
const mock='https://cache.invalid/example'
const body=readFileSync(process.argv[2])
const requests=[]
globalThis.fetch=async (url,opts)=>{
  const viaOriginal=url===base+"names.parquet"
  assert(viaOriginal || url===mock)
  const range=opts.headers.Range
  requests.push([viaOriginal?"original":"cache",range])
  if(requests.length===2) return new Response(null,{status:403})
  const [,lo,end]=/^bytes=(\d*)-(\d+)$/.exec(range)
  const a=lo?Number(lo):body.length-Number(end), b=lo?Number(end)+1:body.length
  assert(a>=0&&a<b&&b<=body.length)
  const res=new Response(body.subarray(a,b),{status:206,headers:{"content-range":"bytes "+a+"-"+(b-1)+"/"+body.length,"content-length":String(b-a)}})
  Object.defineProperties(res,{url:{value:mock},redirected:{value:viaOriginal}})
  return res
}
const data=makeData({base,hyparquet,compressors})
const found=await data.search("signal")
assert.equal(found.length,40)
assert.equal(found.filter(r=>r.coded).length,0)
assert.deepEqual(requests.map(pair=>pair[0]),["original","cache","original"])
assert.equal(requests[0][1],"bytes=-1048576")
assert.equal(requests[1][1],requests[2][1])
await data.search("signal")
assert.equal(requests.length,3)
const back=await data.search("signal",{maxGroups:4})
assert.equal(back[0].id,"Q11536")
assert(back[0].coded)
assert.equal(requests.length,4)
console.log(body.length,"bytes. 4096 rows, 8 groups, 2048 exact Signal labels. First 40 results have no coded item. Reading four groups returns coded Q11536 first.")
console.log("Synthetic 403 on first cached range. Retry, repeated lookup, then a larger search.",JSON.stringify(requests))

// The initial response is handled differently from a subsequent range.
function ignoreRange() {
  const res=new Response(body,{status:200,headers:{"content-length":String(body.length)}})
  Object.defineProperties(res,{url:{value:mock},redirected:{value:true}})
  return res
}
const partial=globalThis.fetch
globalThis.fetch=async (url,opts)=> opts.headers.Range.startsWith("bytes=-")?partial(url,opts):ignoreRange()
const second=makeData({base,hyparquet,compressors})
assert.deepEqual(await second.search("signal"),found)
console.log("200 full file on a subsequent request → same search results")
let calls=0
globalThis.fetch=async ()=>{calls++;return ignoreRange()}
const third=makeData({base,hyparquet,compressors})
let failure
try { await third.search("signal") } catch(e) { failure=e }
assert(failure instanceof Error)
await assert.rejects(third.search("signal"))
assert.equal(calls,1)
console.log("200 full file on the initial suffix request →",failure.message,". Repeat reuses failed open, requests",calls)
globalThis.fetch=async ()=>{throw new TypeError("simulated fetch failure")}
const missed=makeData({base,hyparquet,compressors})
assert.deepEqual(await missed.members(100),[])
assert.deepEqual(await missed.classes(),[])
await assert.rejects(missed.search("signal"),/simulated fetch/)
console.log("network rejection → classes [] members [] search rejects")
