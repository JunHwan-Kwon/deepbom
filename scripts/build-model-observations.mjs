// Append a new observation collection; original inspection receipts stay immutable.
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {serializedStructureEvidence,quantizationObservation} from '../web/lib/serialized-structure-evidence.js';
import {buildHfSafeTensorsContract} from '../web/lib/hf-safetensors-contract.js';
import {buildSafeTensorsQuantizationContract} from '../web/lib/safetensors-quantization-contract.js';
import {embeddedEvidence} from '../web/lib/bom-variants.js';
const args=process.argv.slice(2),opt=(k,v)=>args.includes(k)?args[args.indexOf(k)+1]:v;
const out=opt('--output','evidence/models/observations/2026-12-08-expanded');
const full=opt('--full-input','.local-validation/model-bom-extended-20261208/full');
const sha=b=>createHash('sha256').update(b).digest('hex');
const snapshot='2026-12-08-meta-access';
const source=JSON.parse(gunzipSync(await readFile(`evidence/models/runs/${snapshot}/evidence.json.gz`)));
const producerPaths=['web/lib/floating-quantization-contract.js','web/lib/serialized-structure-evidence.js','web/lib/hf-safetensors-contract.js','web/lib/safetensors-quantization-contract.js','scripts/build-model-observations.mjs'];
const producer=await Promise.all(producerPaths.map(async path=>({path,sha256:sha(await readFile(path))})));
const rows=[];await mkdir(out,{recursive:true});
for(const receipt of source.rows){
 const slug=receipt.repository.replace('/','--')+'-'+sha(Buffer.from(receipt.repository)).slice(0,8),dir=`${full}/${slug}`;
 const original=embeddedEvidence(JSON.parse(await readFile(`evidence/models/variants/2026-12-08-full-analysis/${slug}/cyclonedx-1.7.extended.json`)));
 const index={blocks:original.blocks.map(b=>({...b,file:b.name+'.json.gz'}))},tensors=[],artifacts=[];let model;
 for(const block of index.blocks){
  if(!block.file.startsWith('artifact-')&&block.file!=='model.json.gz')continue;
  const compressed=Buffer.from(block.content,'base64'),raw=gunzipSync(compressed);
  if(sha(compressed)!==block.compressed_sha256||sha(raw)!==block.sha256)throw Error('Input analysis hash mismatch');
  const value=JSON.parse(raw);
  if(block.file==='model.json.gz'){model=value;continue;}
  for(const t of value.structure_analysis.tensors)tensors.push({...t,shard_path:value.path});
  artifacts.push({path:value.path,header_sha256:value.recorded_receipt.header_sha256,source_block:Object.fromEntries(Object.entries(block).filter(([k])=>k!=='content'))});
 }
 const config=model.metadata.find(m=>m.identity.path==='config.json')?.document??null;
 const sidecars=Object.fromEntries(model.metadata.filter(m=>/^(quant_config|quantize_config|quantization_config)\.json$/.test(m.identity.path)).map(m=>[m.identity.path.slice(0,-5),{path:m.identity.path,document:m.document}]));
 const structure=serializedStructureEvidence(config,tensors);
 if(!tensors.length)structure.status='no_tensor_artifact_available';
 const quantization=buildSafeTensorsQuantizationContract(config,tensors,{sidecars});
 const additionalDeclarations=model.metadata.filter(m=>m.identity.path!=='config.json'&&!/^(quant_config|quantize_config|quantization_config)\.json$/.test(m.identity.path)).flatMap(m=>quantizationObservation(m.document,[]).raw_declarations.map(d=>({...d,path:m.identity.path+d.path.slice('config.json'.length)})));
 const data={schema:'deepbom.model_observations.v1',repository:receipt.repository,revision:receipt.revision,source_snapshot:snapshot,producer,
  observed_structure:structure,architecture_semantics:config&&tensors.length?buildHfSafeTensorsContract(config,tensors):null,
  quantization,additional_quantization_declarations:additionalDeclarations,configuration_documents:model.metadata,
  artifacts,prior_inspection_status:receipt.status,boundary:'Recomputed observations preserve all supplied configurations and all tensor namespace groups. Architecture-specific validation is separate. Full payload results are published separately when every selected byte has actually been scanned.'};
 const raw=Buffer.from(JSON.stringify(data)),compressed=gzipSync(raw,{level:9});const file=`${slug}.json.gz`;await writeFile(`${out}/${file}`,compressed);
 rows.push({repository:receipt.repository,revision:receipt.revision,file,sha256:sha(compressed),decoded_sha256:sha(raw),bytes:compressed.length,tensor_count:tensors.length,
  structure_status:structure.status,architecture_semantic_status:data.architecture_semantics?.status??'no_bound_architecture_rule',
  quantization_semantic_status:quantization.status,raw_quantization_declarations:quantization.observed_quantization.declaration_count+additionalDeclarations.length});
 console.log(receipt.repository,tensors.length,compressed.length);
}
const catalog={schema:'deepbom.model_observation_catalog.v1',source_snapshot:snapshot,producer,models:rows};
await writeFile(`${out}/catalog.json`,JSON.stringify(catalog,null,2)+'\n');
console.log('Recorded observations for',rows.length,'models;',rows.reduce((n,r)=>n+r.tensor_count,0),'tensors;',rows.reduce((n,r)=>n+r.raw_quantization_declarations,0),'raw quantization declarations');
