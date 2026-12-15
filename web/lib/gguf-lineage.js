import {GGML_TYPE_TRAITS} from './gguf-storage-types.js';
import {hashSource,readBytes} from './numerical-ir/weight-sources.js';
import {payloadReader} from './fp8-lineage.js';
import {Sha256Accumulator,sha256BytesHex} from './sha256-sync.js';
import {GGUF_KERNEL_SHA256} from './gguf-lineage-build.generated.js';
export const GGUF_METHODS=Object.freeze(['gguf_scalar_reference','gguf_scalar_production']);
export const ggufMethod=method=>GGUF_METHODS.includes(method);
const supported=new Set([2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29]);
const byName=new Map(Object.entries(GGML_TYPE_TRAITS).map(([id,t])=>[t.name,{...t,id:Number(id)}]));
export function ggufProfile(method){return {source:{repository:'https://github.com/ggml-org/llama.cpp',revision:'7bd8282c37fcd9c4d7236106d664761a23318f18',path:'ggml/src/ggml-quants.c'},encoder:method==='gguf_scalar_reference'?'quantize_row_*_ref':'quantize_*',arithmetic:'binary32 scalar; contraction disabled; FP16 scale storage',importance_normalization:'binary32 division by recorded call count',kernel_sha256:GGUF_KERNEL_SHA256,boundary:'Reproduction of tensor payloads under this portable encoder profile. File metadata, automatic type selection, calibration quality and historical build identity are separate claims.'};}
let pending;
async function kernel(){
 pending ||= (async()=>{
  let bytes;
  if(typeof process!=='undefined'&&process.versions?.node){const host=n=>import(`node:${n}`),fs=await host('fs/promises'),path=await host('path'),url=await host('url');const locations=[process.env.DEEPBOM_RUNTIME_ASSET_DIR&&path.join(process.env.DEEPBOM_RUNTIME_ASSET_DIR,'gguf_lineage.wasm'),url.fileURLToPath(new URL('../../pkg/gguf_lineage.wasm',import.meta.url)),url.fileURLToPath(new URL('../pkg/gguf_lineage.wasm',import.meta.url)),path.join(path.dirname(process.execPath),'pkg/gguf_lineage.wasm'),path.join(path.dirname(process.execPath),'deepbom-assets/gguf_lineage.wasm')].filter(Boolean);for(const p of locations){try{bytes=await fs.readFile(p);break;}catch(e){if(e.code!=='ENOENT')throw e;}}if(!bytes)throw Error('GGUF encoder asset is missing. Reinstall the complete package.');}
  else{const r=await fetch(new URL('../../pkg/gguf_lineage.wasm',import.meta.url));if(!r.ok)throw Error('GGUF encoder could not load.');bytes=new Uint8Array(await r.arrayBuffer());}
  if(sha256BytesHex(bytes)!==GGUF_KERNEL_SHA256)throw Error('GGUF encoder digest mismatch.');
  // The numerical module has no filesystem or network capability. libc diagnostic IO is denied.
  const denied=()=>8;const {instance}=await WebAssembly.instantiate(bytes,{wasi_snapshot_preview1:{fd_close:denied,fd_fdstat_get:denied,fd_seek:denied,fd_write:denied}});
  const e=instance.exports;e._initialize();if(e.kernel_abi()!==1)throw Error('GGUF encoder ABI mismatch.');return e;
 })().catch(e=>{pending=null;throw e;});return pending;
}
export async function readImportance(source,{signal}={}){
 if(!source)return null;if(source.size>64*1024*1024)throw Error('Importance matrix exceeds 64 MiB.');
 const hash=await hashSource(source,{signal}),bytes=await readBytes(source),v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);let at=0;
 const int=()=>{if(at+4>bytes.length)throw Error('Truncated importance matrix.');const n=v.getInt32(at,true);at+=4;return n;};
 const text=()=>{const n=int();if(n<0||n>4096||at+n>bytes.length)throw Error('Invalid importance matrix string.');const s=new TextDecoder('utf-8',{fatal:true}).decode(bytes.subarray(at,at+n));at+=n;return s;};
 const n=int();if(n<1||n>100000)throw Error('Invalid importance matrix entry count.');const entries=new Map();
 for(let i=0;i<n;i++){
  signal?.throwIfAborted();const name=text(),calls=int(),count=int();if(!name||entries.has(name)||calls<=0||count<=0||count>4194304||at+count*4>bytes.length)throw Error('Invalid or duplicate importance matrix entry.');
  const weights=new Float32Array(count);let positive=false;for(let j=0;j<count;j++){const x=v.getFloat32(at,true);at+=4;if(!Number.isFinite(x)||x<0)throw Error('Importance weights must be finite and nonnegative.');weights[j]=Math.fround(x/Math.fround(calls));positive ||= weights[j]>0;}if(!positive)throw Error('Empty importance weighting is not supported.');entries.set(name,{calls,weights});
 }
 // Legacy llama.cpp files may append the calibration dataset name.
 if(at<bytes.length){const chunks=int();if(chunks<0)throw Error('Invalid importance chunk count.');if(at<bytes.length)text();}
 if(at!==bytes.length)throw Error('Unrecognized importance matrix trailer.');
 return {entries,identity:{sha256:hash,byte_length:bytes.length,entries:n,normalization:'binary32 division by call count'}};
}
export async function compareGguf({base,source,candidateSource,candidateAnalysis,method,importance,signal,onProgress}){
 const fail=reason=>({status:'not_assessed',reason});
 const t=byName.get(source.dtype);if(!t||!supported.has(t.id)||!['FLOAT16','FLOAT32','BFLOAT16'].includes(base.dtype)||!base.readWindow)return fail('gguf_encoder_or_reference_dtype_not_supported');
 if(candidateAnalysis.gguf.endianness!=='little')return fail('gguf_encoder_requires_little_endian_payload');
 const cols=source.shape[0],n=source.shape.reduce((a,b)=>a*b,1);if(!Number.isSafeInteger(n)||cols%t.block_elements||cols>4194304)return fail('gguf_encoder_row_layout_not_supported');
 const entry=importance?.entries.get(source.name);if(entry&&entry.weights.length!==cols)return fail('importance_matrix_column_count_mismatch');
 if([16,17,19,22,29].includes(t.id)&&!entry)return fail('importance_matrix_required_for_tensor');
 if(method==='gguf_scalar_reference'&&entry)return fail('reference_profile_does_not_use_importance_weights');
 const tensor=candidateAnalysis.tensors.find(x=>x.name===source.name),expectedBytes=n/t.block_elements*t.block_bytes;if(tensor?.byte_length!==expectedBytes)return fail('gguf_block_payload_length_mismatch');
 const read=payloadReader(candidateSource,candidateAnalysis,tensor),e=await kernel();
 const rows=Math.min(Math.floor(1048576/cols)||1,n/cols),values=rows*cols,outBytes=values/t.block_elements*t.block_bytes;
 const xp=e.malloc(values*4),yp=e.malloc(outBytes),wp=entry?e.malloc(cols*4):0;
 if(!xp||!yp||(entry&&!wp)){if(xp)e.free(xp);if(yp)e.free(yp);if(wp)e.free(wp);return fail('gguf_encoder_memory_budget_exceeded');}
 const actualHash=new Sha256Accumulator(),predictionHash=new Sha256Accumulator();let badBytes=0,badBlocks=0;const witnesses=[];
 try{
  if(entry)new Float32Array(e.memory.buffer,wp,cols).set(entry.weights);
  for(let start=0;start<n;start+=values){
   signal?.throwIfAborted();const len=Math.min(values,n-start),a=await base.readWindow(start,len);if(a.reason)return fail(a.reason);if(a.values.some(v=>!Number.isFinite(v)))return fail('nonfinite_reference');
   new Float32Array(e.memory.buffer,xp,len).set(a.values);
   const size=e.encode(t.id,xp,yp,len/cols,cols,wp,method==='gguf_scalar_reference'?1:0);if(size<0)return fail('selected_gguf_encoder_entrypoint_not_supported');if(size!==len/t.block_elements*t.block_bytes)throw Error('GGUF encoder output length mismatch.');
   const predicted=new Uint8Array(e.memory.buffer,yp,size),actual=await read(start/t.block_elements*t.block_bytes,size);let previous=-1;
   for(let j=0;j<size;j++)if(predicted[j]!==actual[j]){badBytes++;const block=Math.floor(j/t.block_bytes);if(block!==previous){badBlocks++;previous=block;}if(witnesses.length<8)witnesses.push({byte_offset:start/t.block_elements*t.block_bytes+j,expected:predicted[j],stored:actual[j]});}
   predictionHash.update(predicted);actualHash.update(actual);onProgress?.({phase:'values',tensor:source.name,completed:start+len,total:n});
  }
 }finally{e.free(xp);e.free(yp);if(wp)e.free(wp);}
 return {status:badBytes?'out_of_bound':'match',reason:null,compared_value_count:String(n),different_value_count:String(badBlocks*t.block_elements),nonfinite_count:'0',numerical_similarity:null,
  gguf_contract:{...ggufProfile(method),type:source.dtype,block_elements:t.block_elements,block_bytes:t.block_bytes,compared_bytes:String(expectedBytes),different_bytes:String(badBytes),different_blocks:String(badBlocks),candidate_payload_sha256:actualHash.digestHex(),predicted_payload_sha256:predictionHash.digestHex(),importance:entry?{...importance.identity,tensor:source.name,columns:cols,calls:entry.calls}:null,witnesses},
  arithmetic:'Pinned scalar encoder; full serialized block payload comparison',difference_unit:'values_in_differing_encoded_blocks'};
}
