import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {analyzeOnnxModel} from '../web/onnx.js';
const args=process.argv.slice(2),root=args[0]||'.local-validation/full-payload-20261208';
const manifest=JSON.parse(await readFile('corpus/major-model-graphs-2026-12-08.manifest.json'));
const models=[];
for(const model of manifest.artifacts.filter(m=>m.file.path.endsWith('.onnx')&&m.companions?.length)){
 const data=await readFile(`.local-validation/major-model-evidence-20261208/cache/full/${model.file.upstream_sha256}`);
 if(createHash('sha256').update(data).digest('hex')!==model.file.upstream_sha256)throw Error('Graph hash mismatch');
 const analysis=analyzeOnnxModel(data,model.file.path),files=[];
 for(const f of model.companions){
  const tensors=analysis.tensors.filter(t=>t.external_data?.length).map(t=>{const d=Object.fromEntries(t.external_data.map(x=>[x.key,x.value]));return {t,d};}).filter(({d})=>d.location===f.path.split('/').pop()).map(({t,d})=>{
   const dtype={FLOAT32:'F32',FLOAT64:'F64',FLOAT:'F32',FLOAT16:'F16',BFLOAT16:'BF16',DOUBLE:'F64',INT64:'I64',INT32:'I32',INT16:'I16',INT8:'I8',UINT8:'U8',UINT16:'U16',UINT32:'U32',UINT64:'U64',BOOL:'BOOL',FLOAT8E4M3FN:'F8_E4M3',FLOAT8E5M2:'F8_E5M2'}[t.dtype];
   if(!dtype||!/^\d+$/.test(d.offset||'0')||!/^\d+$/.test(d.length||''))throw Error('External tensor requires explicit fixed-width shape and range');
   return {name:t.name,dtype,shape:t.shape,data_offset:Number(d.offset||0),byte_length:Number(d.length)};
  });
  if(!tensors.length)throw Error('No external tensor binding');
  files.push({...f,tensors});
 }
 models.push({...model,files,graph_sha256:model.file.upstream_sha256,graph_analysis:analysis});
}
await mkdir(root,{recursive:true});await writeFile(`${root}/onnx-plan.json`,JSON.stringify({models,cache_paths:['.local-validation/major-model-evidence-20261208/cache']}));
console.log(models.map(m=>[m.repository,m.files.map(f=>[f.path,f.tensors.length])]))
