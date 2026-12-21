import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
const base='evidence/models/observations/2026-12-08-expanded/';
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
export async function inspectionFactsLoader(){
 const catalog=JSON.parse(await readFile(base+'catalog.json','utf8'));
 const records=new Map(catalog.models.map(m=>[`${m.repository}@${m.revision}`,m]));
 return async model=>{
  const record=records.get(`${model.repository}@${model.revision}`);if(!record)return null;
  if(!/^[a-zA-Z0-9_.-]+\.json\.gz$/.test(record.file))throw Error('Invalid observation path');
  const bytes=await readFile(base+record.file),decoded=gunzipSync(bytes);
  if(sha(bytes)!==record.sha256||sha(decoded)!==record.decoded_sha256)throw Error('Observation digest mismatch');
  const doc=JSON.parse(decoded);
  if(doc.repository!==model.repository||doc.revision!==model.revision)throw Error('Observation identity mismatch');
  const s=doc.observed_structure;if(s?.status!=='observed')return null;
  const inventory=s.dtype_inventory.map(t=>[t.dtype,t.tensor_count]);
  if(inventory.reduce((n,[,count])=>n+count,0)!==s.tensor_count)throw Error('Tensor inventory count mismatch');
  const files=doc.artifacts.map(a=>a.path);
  if(new Set(files).size!==files.length)throw Error('Duplicate observation artifact');
  const config=s.configuration||{};
  return {files,dtypes:inventory.map(([dtype])=>dtype),dtype_inventory:inventory,tensor_count:s.tensor_count,
   elements:s.serialized_elements_decimal,declared_architecture:[...new Set([...(Array.isArray(config.architectures)?config.architectures:[]),config.model_type].filter(Boolean))],
   evidence_source:{path:base+record.file,sha256:record.sha256}};
 };
}
export function storageTypes(dtypes){
 return [...new Set(dtypes.flatMap(t=>({FLOAT32:['fp32'],F32:['fp32'],FLOAT16:['fp16'],F16:['fp16'],BF16:['bf16'],BFLOAT16:['bf16'],INT8:['int8'],UINT8:['int8','uint8'],I8:['int8'],U8:['int8','uint8'],F8_E4M3:['fp8'],F8_E5M2:['fp8'],FLOAT8E4M3FN:['fp8'],FLOAT8E5M2:['fp8']}[t]||[t.toLowerCase()])))];
}
