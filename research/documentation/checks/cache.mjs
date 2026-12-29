/** Exercise the unmodified Space reader at the advertised cache size. All bytes local.
 * Use synthetic column arrays at the hyparquet interface. See ranges.mjs for actual files.
 */
import assert from "node:assert/strict"
import {makeData,neighbours} from "../../../space/data.js"
const N=240001, K=25, base="https://fixture.invalid/"
let requested=0
globalThis.fetch=async (url,opts)=>{
  assert.equal(url,base+"postings.parquet")
  assert.equal(opts.headers.Range,"bytes=-1048576")
  const r=new Response("PAR1",{status:206,headers:{"content-length":"4","content-range":"bytes 0-3/4"}})
  Object.defineProperty(r,"url",{value:url})
  return r
}
const cols=["feature","id","unit16"]
const hyparquet={
  parquetMetadataAsync: async ()=>({row_groups:Array.from({length:K},(_,f)=>({
    num_rows:N,columns:[{meta_data:{path_in_schema:["feature"],statistics:{min_value:f,max_value:f},total_compressed_size:1,data_page_offset:0}}]
  }))}),
  parquetSchema: ()=>({children:cols.map(name=>({element:{name}}))}),
  parquetRead: async ({columns,rowStart,rowEnd,onChunk})=>{
    requested++
    assert.equal(rowEnd-rowStart,N)
    for(const columnName of columns){
      const columnData=columnName==="feature"?new Uint16Array(N).fill(rowStart/N):
        columnName==="id"?new Uint32Array(N).map((_,j)=>j+1):new Uint16Array(N).fill(12345)
      onChunk({columnName,columnData,rowStart,rowEnd})
    }
  }
}
const data=makeData({base,hyparquet,compressors:{}})
const tick=()=>new Promise(done=>setImmediate(done))
for(let f=0;f<K;f++) {
  assert.equal((await data.postings(f)).length,N)
  await tick()
}
assert.equal(requested,K)
let bytes=0
for(let f=0;f<K;f++){
  const p=await data.postings(f)
  assert.equal(p.length,N)
  for(const key of ['ids','units','kindAt','kinds'])bytes+=p[key].byteLength
}
assert.equal(requested,K)
assert.equal(bytes,K*(12*N+4))
console.log("cache after",K,"features ×",N,"rows:",K*N,"retained.",bytes,"typed-array bytes with no kinds.")
console.log("Second pass, additional column reads",requested-K)
const settled=Promise.resolve({length:N})
assert.equal(await Promise.race([settled.then(x=>x.length),0]),0)
console.log("Even a settled read → 0 in the size check")
const long={features:Array.from({length:33},(_,j)=>j),weights:Array(33).fill(1),norm:Math.sqrt(33),id:"Q1"}
const one={postings:async f=>({length:f===0?1:0,ids:[2],units:[1],kindsOf:()=>[]})}
const {near,seed}=await neighbours(one,long,{top:33})
assert.deepEqual(near[0].shared,[0,32])
assert.equal(near[0].similarity,1/long.norm)
assert.deepEqual((await neighbours(one,long,{top:16})).near[0].shared,[0])
console.log("top=33, one actual hit at position 0 gives shared",near[0].shared,". The page's top=16 gives [0].")
const noLimit=await neighbours(one,long,{limit:0})
assert.equal(noLimit.near.length,1)
console.log("limit=0 yields",noLimit.near.length,"on a nonempty list. The page requests Infinity.")
