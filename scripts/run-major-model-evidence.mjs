import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { gzipSync } from 'node:zlib';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readMetadataModelFile, parseStrictJson } from '../web/lib/metadata-model-adapters.js';
import { buildHfSafeTensorsContract } from '../web/lib/hf-safetensors-contract.js';
import { buildSafeTensorsQuantizationContract } from '../web/lib/safetensors-quantization-contract.js';
import { mapLimit, fileRecord, sourceFile, smallFile, wholeFile, sha256 } from './major-model-evidence-lib.mjs';

const args=process.argv.slice(2), option=(name,fallback)=>{const at=args.indexOf(name);return at<0?fallback:args[at+1];};
const root=option('--work-dir','.local-validation/major-model-evidence-20261208');
const manifestPath=option('--manifest','corpus/major-model-evidence-2026-12-08.manifest.json');
const cache=path.join(root,'cache'), receipts=path.join(root,'receipts');await mkdir(receipts,{recursive:true});
const fullLimit=Number(option('--max-full-gib','16'))*1024**3, fullPerModel=Number(option('--max-full-per-model-gib','2'))*1024**3;
if(!Number.isFinite(fullPerModel)||fullPerModel<0)throw Error('Invalid full per-model budget');
const fullEnabled=args.includes('--full');const selectedRepo=option('--repository',null);
const approvedGated=args.includes('--include-approved-gated');
if(approvedGated)await(await import('./major-model-evidence-auth.mjs')).installApprovedHubFetch();
if(!Number.isFinite(fullLimit)||fullLimit<0||fullLimit>64*1024**3)throw Error('Full transfer budget must be 0..64 GiB');

let manifest;
if(args.includes('--prepare')){
 const selection=JSON.parse(await readFile(path.join(root,'selection.json'),'utf8'));
 const models=[];
 for(const selected of selection.models){
  const bytes=await readFile(path.join(root,'metadata',selected.repository.replace('/','--')+'.json'));
  const data=JSON.parse(bytes);if(!/^[a-f0-9]{40}$/.test(data.sha)||data.id!==selected.repository)throw Error('Inconsistent Hub metadata');
  const all=(data.siblings||[]).filter(row=>/\.(safetensors|gguf)$|\.safetensors\.index\.json$|(^|\/)(config|quant_config|quantize_config|quantization_config|model_index)\.json$/.test(row.rfilename)).map(fileRecord);
  models.push({...selected,revision:data.sha,created_at:data.createdAt,modified_at:data.lastModified,downloads_observed:data.downloads,
   task:data.pipeline_tag??null,gated:data.gated||false,license_declaration:data.cardData?.license??null,
   api_metadata_snapshot_sha256:sha256(bytes),files:all,
   repository_model_file_count:(data.siblings||[]).filter(row=>/\.(safetensors|gguf|onnx|bin|pt|pth|tflite)$/.test(row.rfilename)).length});
 }
 manifest={schema:'deepbom.major_model_evidence_manifest.v1',observed_date:selection.observed_date,selection_policy:selection.selection_policy,
  artifact_scope:'Root SafeTensors shard-index closure where available; otherwise all SafeTensors including nested model components. GGUF-only repositories retain every published GGUF variant. Other formats are recorded separately.',
  redistribution_boundary:'Only derived evidence, source locators and identities are published. Original weights and downloaded metadata stay in the local cache.',models};
 await writeFile(manifestPath,JSON.stringify(manifest,null,2)+'\n');
}else manifest=JSON.parse(await readFile(manifestPath,'utf8'));

const producerFiles=['web/lib/serialized-structure-evidence.js','web/lib/floating-quantization-contract.js','web/lib/metadata-model-adapters.js','web/lib/tensor-numerical-integrity.js','web/lib/hf-safetensors-contract.js','web/lib/safetensors-quantization-contract.js','web/lib/scalar-types.generated.js','scripts/major-model-evidence-lib.mjs','scripts/major-model-evidence-oracle.py','scripts/run-major-model-evidence.mjs',...(approvedGated?['scripts/major-model-evidence-auth.mjs']:[])];
const producer={version:JSON.parse(await readFile('release/version.json','utf8')).base_version,files:await Promise.all(producerFiles.map(async file=>({path:file,sha256:sha256(await readFile(file))})))};
const producerHash=sha256(Buffer.from(JSON.stringify(producer)));
const plans=[];
for(const model of manifest.models.filter(m=>(!selectedRepo||m.repository===selectedRepo)&&(!args.includes('--only-gated')||m.gated))){
 const plan={model,files:[],metadata:[],full:false};
 if(model.gated&&!approvedGated){plan.skip='access_restricted';plans.push(plan);continue;}
 try{
  const metas=model.files.filter(f=>f.path.endsWith('.json'));
  plan.metadata=await mapLimit(metas,3,async descriptor=>{const file=await smallFile(model,descriptor,cache);return {identity:file.identity,document:parseStrictJson(file.bytes.toString('utf8'),descriptor.path)};});
  plan.index=plan.metadata.find(row=>/^[^/]+\.safetensors\.index\.json$/.test(row.identity.path));
  if(plan.index){
   const map=plan.index.document.weight_map;if(!map||typeof map!=='object'||Array.isArray(map))throw Error('Invalid shard weight map');
   plan.files=[...new Set(Object.values(map))].map(name=>{const file=model.files.find(f=>f.path===name&&f.path.endsWith('.safetensors'));if(!file)throw Error('Missing indexed shard '+name);return file;});
  }else{
   const safe=model.files.filter(f=>f.path.endsWith('.safetensors'));
   plan.files=safe.length?safe:model.files.filter(f=>f.path.endsWith('.gguf'));
  }
  if(!plan.files.length)plan.skip='no_selected_inspectable_weights';
  if(plan.files.length>1024)throw Error('More than 1024 selected model files');
 }catch(error){plan.error=String(error.message||error);if(model.gated&&/HTTP (401|403)\b/.test(plan.error))plan.skip='access_restricted';}
 plans.push(plan);
}
let fullBytes=0;
for(const plan of [...plans].sort((a,b)=>bytes(a)-bytes(b))){
 if(plan.skip||plan.error||!plan.files.length)continue;
 const size=bytes(plan);
 if(fullEnabled&&size<=fullPerModel&&fullBytes+size<=fullLimit&&plan.files.every(f=>f.upstream_sha256)){
  plan.full=true;fullBytes+=size;
 }
}
if(fullEnabled&&plans.some(p=>!p.skip&&!p.error&&!p.full))console.warn('Bounded legacy collection leaves some payloads unscanned. Use scripts/prepare-full-payload-plan.py and scripts/scan-model-payloads.py for complete streaming verification without a model-size cutoff.');
console.log(JSON.stringify({models:plans.length,full_models:plans.filter(p=>p.full).length,full_bytes:fullBytes,header_models:plans.filter(p=>!p.skip&&!p.error&&!p.full).length,restricted:plans.filter(p=>p.skip==='access_restricted').length}));
await writeFile(path.join(root,'plan.json'),JSON.stringify(plans.map(p=>({repository:p.model.repository,files:p.files.map(f=>f.path),bytes:bytes(p),full:p.full,skip:p.skip,error:p.error})),null,2)+'\n');

const rows=await mapLimit(plans,3,async(plan,index)=>{
 const model=plan.model,out=path.join(receipts,model.repository.replace('/','--')+'.json');
 try{
  const prior=JSON.parse(await readFile(out,'utf8'));if(!args.includes('--retry')&&['structure_verified','full_file_verified'].includes(prior.status)&&prior.revision===model.revision&&prior.producer_sha256===producerHash&&prior.requested_full===plan.full){console.log(`[${index+1}/${plans.length}] ${model.repository}: cached ${prior.status}`);return prior;}
 }catch(error){if(error.code!=='ENOENT')throw error;}
 const row={repository:model.repository,revision:model.revision,task:model.task,created_at:model.created_at,license_declaration:model.license_declaration,
  producer_sha256:producerHash,requested_full:plan.full,source:'https://huggingface.co/'+model.repository+'/tree/'+model.revision,
  status:plan.skip||(plan.error?'failed':'running'),error:plan.error??null,files:[],metadata:plan.metadata.map(m=>m.identity),
  model_execution:false,performance_or_accuracy_measured:false,approved_access_requested:approvedGated&&Boolean(model.gated),
  installed_bundle_index_limit_exceeded:plan.metadata.some(m=>m.identity.path.endsWith('.safetensors.index.json')&&m.identity.size_bytes>16*1024**2)};
 if(!plan.skip&&!plan.error){
  try{
   let aggregateTensors=[];
   row.files=await mapLimit(plan.files,3,async descriptor=>{
    const format=descriptor.path.endsWith('.gguf')?'gguf':'safetensors';
    const fullPath=plan.full?await wholeFile(model,descriptor,cache):null;
    const source=sourceFile(model,descriptor,cache,{fullPath});
    const first=await readMetadataModelFile(source,format,{scanMode:'structure'});
    const second=await readMetadataModelFile(source,format,{scanMode:'structure'});
    if(JSON.stringify(first.analysis)!==JSON.stringify(second.analysis))throw Error('Structure analysis is not deterministic');
    const analysis=first.analysis;
    let oracle=null;
    if(format==='safetensors'){
     const result=spawnSync('python3',[fileURLToPath(new URL('./major-model-evidence-oracle.py',import.meta.url))],{input:JSON.stringify([{header_hex:Buffer.from(first.retainedBytes).toString('hex'),file_size:descriptor.size_bytes}]),encoding:'utf8',maxBuffer:64*1024**2});
     if(result.status!==0)throw Error('Independent integer oracle failed: '+result.stderr.trim());
     oracle=JSON.parse(result.stdout)[0];
     if(oracle.tensor_count!==analysis.tensors.length)throw Error('Independent tensor count mismatch');
     for(const tensor of analysis.tensors){if(oracle.tensors[tensor.name]?.bytes!==String(tensor.byte_length))throw Error('Independent tensor byte count mismatch: '+tensor.name);}
     delete oracle.tensors;
    }
    for(const tensor of analysis.tensors)aggregateTensors.push({...tensor,shard_path:descriptor.path});
    let integrity={status:'not_assessed_structure_only',assessed_tensor_bytes:0};
    if(fullPath){const full=await readMetadataModelFile(source,format,{scanMode:'integrity'});integrity=full.analysis.tensor_numerical_integrity;}
    const result={...descriptor,format,verification:fullPath?'entire_file_sha256_and_payload_scan':'bounded_header_ranges',verified_file_sha256:fullPath?descriptor.upstream_sha256:null,
     ranges:[...source.reads.values()].filter(r=>r.end_exclusive<=first.retainedBytes.length),header_sha256:sha256(first.retainedBytes),header_bytes:first.retainedBytes.length,
     structure_analysis_sha256:sha256(Buffer.from(JSON.stringify(analysis))),structure_repeat_count:2,tensor_count:analysis.tensors.length,
     serialized_elements_decimal:oracle?.serialized_elements_decimal??null,tensor_bytes_decimal:oracle?.tensor_bytes_decimal??String(analysis.tensors.reduce((n,t)=>n+BigInt(t.byte_length||0),0n)),
     dtypes:[...new Set(analysis.tensors.map(t=>t.dtype))].sort(),independent_integer_oracle:oracle?'passed':'not_run_for_gguf',
     numerical_integrity:{status:integrity.status,assessed_tensor_bytes:integrity.assessed_tensor_bytes??0,unassessed_tensor_bytes:integrity.unassessed_tensor_bytes??null,
      decoded_value_count:integrity.decoded_value_count??null,nonfinite_value_count:integrity.nonfinite_value_count??null},
     mac_assessment:analysis.mac_assessment??null,total_macs:analysis.total_macs??null};
    if(analysis.total_macs!==null&&analysis.total_macs!==undefined)throw Error('Graphless weights unexpectedly claim whole-model MACs');
    return result;
   });
   row.files.sort((a,b)=>a.path.localeCompare(b.path));aggregateTensors.sort((a,b)=>a.shard_path.localeCompare(b.shard_path)||a.name.localeCompare(b.name));
   const indexes=plan.index?[plan.index]:plan.metadata.filter(m=>m.identity.path.endsWith('.safetensors.index.json'));
   for(const index of indexes){
    const directory=index.identity.path.includes('/')?index.identity.path.slice(0,index.identity.path.lastIndexOf('/')+1):'';
    const mapping=index.document.weight_map;if(!mapping||typeof mapping!=='object'||Array.isArray(mapping))throw Error('Invalid shard weight map');
    const paths=new Set(Object.values(mapping).map(name=>directory+name));const names=new Set();
    for(const tensor of aggregateTensors.filter(t=>paths.has(t.shard_path))){if(names.has(tensor.name)||directory+mapping[tensor.name]!==tensor.shard_path)throw Error('Shard index/tensor binding mismatch '+tensor.name);names.add(tensor.name);}
    if(names.size!==Object.keys(mapping).length)throw Error('Shard index references missing tensors');
   }
   row.shard_index_status=indexes.length?'complete_bidirectional':'not_applicable_selected_individual_files';
   const config=plan.metadata.find(m=>m.identity.path==='config.json');
   if(config&&(plan.index||plan.files.length===1)&&plan.files.every(f=>f.path.endsWith('.safetensors'))){
    const contract=buildHfSafeTensorsContract(config.document,aggregateTensors),quant=buildSafeTensorsQuantizationContract(config.document,aggregateTensors);
    row.architecture={model_type:contract.model_type,status:contract.status,architecture_kind:contract.architecture_kind??null,tensor_contract_status:contract.tensor_contract?.status??null,canonical_shape_mismatch_count:contract.tensor_contract?.canonical_tensor_shape_mismatch_count??null,contract_sha256:sha256(Buffer.from(JSON.stringify(contract)))};
    row.quantization={status:quant.status,method:quant.method??quant.quant_method??null,contract_sha256:sha256(Buffer.from(JSON.stringify(quant)))};
   }else row.architecture={status:'not_assessed_no_single_config_bound_model'};
   row.status=plan.full?'full_file_verified':'structure_verified';
   row.selected_file_count=row.files.length;row.selected_bytes=bytes(plan);row.tensor_count=row.files.reduce((n,f)=>n+f.tensor_count,0);
  }catch(error){row.status=model.gated&&/HTTP (401|403)\b/.test(String(error.message||error))?'access_restricted':'failed';row.error=String(error.stack||error).replaceAll(process.cwd()+'/','');}
 }
 row.completed_at=new Date().toISOString();await writeFile(out,JSON.stringify(row,null,2)+'\n');console.log(`[${index+1}/${plans.length}] ${model.repository}: ${row.status}${row.error?' — '+row.error.split('\n')[0]:''}`);return row;
});
const result={schema:'deepbom.major_model_evidence.v1',generated_at:new Date().toISOString(),manifest_sha256:sha256(await readFile(manifestPath)),producer,producer_sha256:producerHash,
 method:{model_execution:false,numerical_scan:'Full payload only for entire_file_sha256_and_payload_scan; range-only files do not validate weight values or full file SHA-256.',independent_oracle:'Python arbitrary-precision integer shape/dtype/offset arithmetic for every inspected SafeTensors tensor.',full_transfer_budget_bytes:fullLimit,selected_full_transfer_bytes:fullBytes,full_per_model_limit_bytes:fullPerModel,header_analysis_repeats:2,original_model_files_redistributed:false},
 summary:{models:rows.length,publishers:new Set(rows.map(r=>r.repository.split('/')[0])).size,status_counts:Object.fromEntries([...new Set(rows.map(r=>r.status))].map(status=>[status,rows.filter(r=>r.status===status).length])),files:rows.reduce((n,r)=>n+r.files.length,0),tensors:rows.reduce((n,r)=>n+(r.tensor_count||0),0)},rows};
await writeFile(path.join(root,'evidence.json'),JSON.stringify(result,null,2)+'\n');
await writeFile(path.join(root,'evidence.json.gz'),gzipSync(Buffer.from(JSON.stringify(result)+'\n'),{level:9,mtime:0}));
console.log(JSON.stringify(result.summary));if(rows.some(r=>r.status==='failed'))process.exitCode=1;
function bytes(plan){return plan.files.reduce((n,f)=>n+f.size_bytes,0);}
