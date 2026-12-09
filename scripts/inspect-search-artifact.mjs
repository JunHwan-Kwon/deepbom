import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gzipSync} from 'node:zlib';
import {basename,join} from 'node:path';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {analyzeOnnxModel} from '../web/onnx.js';
import {readMetadataModelFile} from '../web/lib/metadata-model-adapters.js';
import {buildSearchProfile} from '../web/lib/model-search.js';
import {graphFromAnalysis} from '../web/lib/model-search-graph.js';
const [input,descriptorPath,output]=process.argv.slice(2);
if(!input||!descriptorPath||!output)throw Error('Usage: node scripts/inspect-search-artifact.mjs INPUT DESCRIPTOR OUTPUT_DIRECTORY');
const sha=b=>createHash('sha256').update(b).digest('hex'),descriptor=JSON.parse(await readFile(descriptorPath));
if(!['apache-2.0','mit','bsd-2-clause','bsd-3-clause'].includes(descriptor.license)||descriptor.access!=='anonymous_public')throw Error('Explicit supported public license selection is required.');
const bytes=await readFile(input);
if(bytes.length>512*1024*1024||sha(bytes)!==descriptor.artifact_sha256)throw Error('Artifact identity or size mismatch.');
await initializeNumericalWasm();let analysis;
const format=descriptor.format||basename(input).split('.').at(-1);
if(format==='onnx')analysis=analyzeOnnxModel(bytes,descriptor.path);
else if(format==='tflite'){const wasm=await initializeNumericalWasm();analysis=wasm.analyze_tflite_for_target(bytes,descriptor.path,'android_mid_a55');}
else if(['gguf','safetensors'].includes(format))({analysis}=await readMetadataModelFile(new File([bytes],descriptor.path),format,{scanMode:'structure'}));
else throw Error('Unsupported public Search artifact format.');
const id=descriptor.repository.replaceAll('/','--')+'-'+descriptor.revision.slice(0,8)+'-'+descriptor.artifact_sha256.slice(0,12);
const profile=buildSearchProfile({identity:{id,repository:descriptor.repository,revision:descriptor.revision,artifact_sha256:descriptor.artifact_sha256},
 tensors:analysis.tensors,configuration:analysis.configuration||{},graph:graphFromAnalysis(analysis),
 scope:{source:'pinned_public_artifact',format,structure:'complete serialized file parsed; graph scope and unexpanded attributes recorded separately',selected_files:[descriptor.path],payload_status:'file_hash_verified_values_not_scanned',completed_payload_files:0,planned_payload_files:1,model_execution:false},
 provenance:[descriptor]});
const raw=Buffer.from(JSON.stringify(profile)),compressed=gzipSync(raw,{level:9}),file=`profiles/${id}-${sha(raw).slice(0,16)}.json.gz`;
await mkdir(join(output,'profiles'),{recursive:true});
try{await writeFile(join(output,file),compressed,{flag:'wx'});}catch(e){if(e.code!=='EEXIST'||sha(await readFile(join(output,file)))!==sha(compressed))throw e;}
const {modules,layout_features,...summary}=profile.summary;
const row={id,repository:descriptor.repository,revision:descriptor.revision,artifact_sha256:descriptor.artifact_sha256,format,license:descriptor.license,task:descriptor.task||null,
 hub:{observed_at:descriptor.observed_at,source_url:descriptor.source_url,source_sha256:descriptor.source_sha256||null,downloads:descriptor.downloads??null,likes:descriptor.likes??null,base_models:descriptor.base_models||[],base_model_relation:descriptor.base_model_relation||'base_model'},
 profile:{file,sha256:sha(compressed),decoded_sha256:sha(raw),bytes:compressed.length,decoded_bytes:raw.length},
 evidence:{bom_directory:null,source_descriptor:descriptor,artifact_sha256:descriptor.artifact_sha256,payload_status:profile.scope.payload_status,completed_payload_files:0,planned_payload_files:1},
 source_url:descriptor.source_url,license_url:descriptor.license_url};
await mkdir(join(output,'records'),{recursive:true});
const record=`records/${id}-${sha(Buffer.from(JSON.stringify(row))).slice(0,16)}.json`;
try{await writeFile(join(output,record),JSON.stringify(row)+'\n',{flag:'wx'});}catch(e){if(e.code!=='EEXIST'||(await readFile(join(output,record),'utf8'))!==JSON.stringify(row)+'\n')throw e;}
console.log(JSON.stringify({record,file,id,nodes:profile.graph?.nodes.length||0,tensors:profile.tensors.length}));
