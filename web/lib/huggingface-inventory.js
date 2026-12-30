import {hfFileUrl, readBoundedResponse} from './huggingface-input.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
export const HEADER_LIMIT = 4 * 1024 * 1024;
// A virtual read-only File lets the existing, bounded format parsers remain the oracle.
export async function readHuggingFaceInventory(catalog, path, {fetchImpl=fetch,signal=AbortSignal.timeout(60000),onProgress=()=>{}}={}) {
 const row=catalog.files.find(f=>f.path===path),format=path.split('.').at(-1).toLowerCase();
 if(!row||!['gguf','safetensors'].includes(format)||!Number.isSafeInteger(row.size)||row.size<8)throw Error('Header inventory requires a GGUF or SafeTensors file with a recorded size.');
 if(catalog.gated||catalog.private)throw Error('Public inventory supports ungated public repositories only.');
 let transferred=0,cached=new Uint8Array();
 const file={name:path,size:row.size,slice(start,end){return {async arrayBuffer(){
  if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start!==0||end>HEADER_LIMIT||end>row.size||end<=0)throw Error('The header exceeds the 4 MiB browser inventory limit. Use a full local inspection.');
  if(cached.length>=end)return cached.slice(start,end).buffer;
  const from=cached.length,response=await fetchImpl(hfFileUrl(catalog.repository,catalog.revision,path),{headers:{Range:`bytes=${from}-${end-1}`},signal,credentials:'omit'});
  const match=/^bytes (\d+)-(\d+)\/(\d+)$/.exec(response.headers.get('content-range')||'');
  if(response.status!==206||!match||Number(match[1])!==from||Number(match[2])!==end-1||Number(match[3])!==row.size){await response.body?.cancel();throw Error('The source did not honor the exact byte range. No full model download was attempted.');}
  const bytes=await readBoundedResponse(response,end-from,{signal});if(bytes.length!==end-from)throw Error('The header range is incomplete.');
  const next=new Uint8Array(end);next.set(cached);next.set(bytes,from);cached=next;transferred+=bytes.length;onProgress(transferred);return cached.slice(0,end).buffer;
 }}}};
 const {readMetadataModelFile}=await import('./metadata-model-adapters.js');
 const {analysis}=await readMetadataModelFile(file,format,{scanMode:'structure'});
 const body={schema:'deepbom.header_inventory.v1',source:{repository:catalog.repository,revision:catalog.revision,path,size:row.size,publisher_sha256:row.sha256},format,
  acquisition:{method:'http_range_header_only',bytes_read:transferred,full_file_sha256_verified:false},
  tensors:analysis.tensors.map(t=>({name:t.name,dtype:t.dtype,shape:t.shape})),
  license:catalog.license??null,base_model:catalog.base_model??null,
  boundary:'Header inventory only. Publisher digest, license and base-model metadata are declarations. Payload values, whole-file identity, runtime behavior and ancestry are not verified.'};
 return {...body,inventory_sha256:sha256TextHex(canonicalJson(body))};
}
