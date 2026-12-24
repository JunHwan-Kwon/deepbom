import {readFile} from 'node:fs/promises';
import {writeSearchProfile} from './write-search-profile.mjs';
import {sha256 as sha} from './major-model-evidence-lib.mjs';
import {basename} from 'node:path';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {analyzeOnnxModel} from '../web/onnx.js';
import {readMetadataModelFile} from '../web/lib/metadata-model-adapters.js';
import {buildSearchProfile} from '../web/lib/model-search.js';
import {graphFromAnalysis} from '../web/lib/model-search-graph.js';
const [input,descriptorPath,output]=process.argv.slice(2);
if(!input||!descriptorPath||!output)throw Error('Usage: node scripts/inspect-search-artifact.mjs INPUT DESCRIPTOR OUTPUT_DIRECTORY');
const descriptor=JSON.parse(await readFile(descriptorPath));
if(!['apache-2.0','mit','bsd-2-clause','bsd-3-clause','agpl-3.0','cc-by-4.0','NOASSERTION'].includes(descriptor.license)||descriptor.access!=='anonymous_public'||(['agpl-3.0','cc-by-4.0','NOASSERTION'].includes(descriptor.license)&&descriptor.redistribution!=='derived_metadata_only'))throw Error('Explicit supported public license selection is required.');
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
const published=await writeSearchProfile(profile,{...descriptor,format},output);
console.log(JSON.stringify({...published,nodes:profile.graph?.nodes.length||0,tensors:profile.tensors.length}));
