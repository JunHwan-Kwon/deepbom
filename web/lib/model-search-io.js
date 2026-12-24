import {graphFromAnalysis} from './model-search-graph.js';
import {buildSearchProfile,validateSearchProfile,SEARCH_PROFILE} from './model-search.js';
import {embeddedEvidence,decodeEvidenceBlock} from './bom-variants.js';
const MAX_DECODED=128*1024*1024,MAX_COMPRESSED=24*1024*1024;
export async function searchDigest(bytes){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');}
export async function decodeSearchAsset(bytes,record){
  if(!Number.isSafeInteger(record.bytes)||record.bytes<1||record.bytes>MAX_COMPRESSED||bytes.length!==record.bytes)throw Error('Search asset byte length mismatch.');
  if(!Number.isSafeInteger(record.decoded_bytes)||record.decoded_bytes<1||record.decoded_bytes>MAX_DECODED)throw Error('Search asset exceeds decoded limit.');
  if(await searchDigest(bytes)!==record.sha256)throw Error('Search asset SHA-256 mismatch.');
  const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')).getReader(),chunks=[];let size=0;
  try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>record.decoded_bytes)throw Error('Search asset expands beyond its declared size.');chunks.push(value);}}finally{await reader.cancel().catch(()=>{});}
  if(size!==record.decoded_bytes)throw Error('Decoded search asset byte length mismatch.');
  const raw=new Uint8Array(size);let at=0;for(const chunk of chunks){raw.set(chunk,at);at+=chunk.length;}
  if(await searchDigest(raw)!==record.decoded_sha256)throw Error('Decoded search asset SHA-256 mismatch.');
  return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw));
}
export async function fetchSearchAsset(base,record){
  if(!/^(?:profiles\/[\w.-]+|index-[\w.-]+|atlas-evidence-[a-f0-9]{16})\.json\.gz$/.test(record.file))throw Error('Invalid search asset path.');
  const response=await fetch(new URL(record.file,base),{credentials:'omit',referrerPolicy:'no-referrer'});
  if(!response.ok)throw Error(`Search asset could not load (${response.status}).`);
  const reader=response.body.getReader(),chunks=[];let size=0;
  try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>MAX_COMPRESSED||size>record.bytes)throw Error('Search download exceeds its declared size.');chunks.push(value);}}finally{await reader.cancel().catch(()=>{});}
  const bytes=new Uint8Array(size);let at=0;for(const chunk of chunks){bytes.set(chunk,at);at+=chunk.length;}
  return decodeSearchAsset(bytes,record);
}
function tensorSource(document){
  if(document?.schema?.startsWith('deepbom.artifact_ir.'))return document.storage_topology?.objects;
  for(const source of [document?.analysis,document?.structure_analysis,document])if(Array.isArray(source?.tensors))return source.tensors;
  if(document?.artifact_ir)return tensorSource(document.artifact_ir);
  return null;
}
export async function profileFromSearchDocument(document,{filename='Local evidence',sha256=null}={}){
  if(!document||typeof document!=='object')throw Error('A DEEPBOM analysis, Artifact IR, Extended BOM or Search profile is required.');
  const identity={label:filename,input_sha256:sha256,local:true};
  if(document.schema===SEARCH_PROFILE){const profile=validateSearchProfile(document);profile.identity=identity;profile.scope={...profile.scope,source:'local_import_unverified',local:true};if(profile.scope.weight_lineage){profile.scope.supplied_weight_lineage_claim=profile.scope.weight_lineage;delete profile.scope.weight_lineage;}profile.provenance=[];return profile;}
  let tensors=tensorSource(document),configuration=document.configuration||document.analysis?.configuration||{};
  if(!tensors&&(document.bomFormat||document.spdxVersion||document['@graph'])){
    const evidence=embeddedEvidence(document);if(!Array.isArray(evidence.blocks)||evidence.blocks.length>4096)throw Error('Extended evidence block limit exceeded.');
    tensors=[];let size=0;
    for(const block of evidence.blocks){size+=block.byte_length;if(!Number.isSafeInteger(size)||size>MAX_DECODED)throw Error('Extended evidence exceeds the 128 MiB decoded input limit.');
      const value=await decodeEvidenceBlock(block,{maxBytes:MAX_DECODED}),rows=tensorSource(value);
      if(rows)for(const t of rows)tensors.push({...t,shard_path:value.path||t.shard_path});
      if(block.name==='model')configuration=value.metadata?.find(m=>m.identity?.path==='config.json')?.document||{};
    }
  }
  if(!tensors)throw Error('No tensor inventory found. Standard BOMs do not contain the analysis; use Extended or export Artifact IR from the workspace.');
  return buildSearchProfile({identity,tensors,configuration,graph:document.graph||graphFromAnalysis(document.analysis||document.structure_analysis||document),scope:{local:true,source:'local_import_unverified',structure:'supplied named tensor inventory; file completeness is not established by this import',model_execution:false},provenance:sha256?[{input_sha256:sha256}]:[]});
}
export async function profileFromSearchFiles(files,onStatus=()=>{}){
  if(!Array.isArray(files)||!files.length||files.length>20000)throw Error('Select a model file or a bounded shard package.');
  onStatus('Preparing the local artifact parser…');
  const {initializeNumericalWasm}=await import('./numerical-wasm.js');
  await initializeNumericalWasm();
  if(files.length===1&&/\.json(?:\.gz)?$/i.test(files[0].name)){
    const file=files[0];if(file.size>MAX_DECODED)throw Error('JSON input exceeds 128 MiB.');
    const bytes=new Uint8Array(await file.arrayBuffer());let raw=bytes;
    if(file.name.endsWith('.gz')){
      const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')).getReader(),chunks=[];let size=0;
      try{for(;;){const{done,value}=await reader.read();if(done)break;size+=value.length;if(size>MAX_DECODED)throw Error('Decoded JSON input exceeds 128 MiB.');chunks.push(value);}}finally{await reader.cancel().catch(()=>{});}
      raw=new Uint8Array(size);let at=0;for(const chunk of chunks){raw.set(chunk,at);at+=chunk.length;}
    }
    const {parseStrictJson}=await import('./metadata-model-adapters.js');
    return profileFromSearchDocument(parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(raw),file.name),{filename:file.name,sha256:await searchDigest(bytes)});
  }
  onStatus('Reading local tensor headers. Model weights stay on this device.');
  let analysis,artifactHash=null;
  if(files.length===1&&/\.onnx$/i.test(files[0].name)){
    if(files[0].size>512*1024*1024)throw Error("ONNX Search input exceeds 512 MiB; export Artifact IR with the CLI.");
    onStatus("Reading the ONNX structure locally and hashing the complete file…");
    const bytes=new Uint8Array(await files[0].arrayBuffer()),{analyzeOnnxModel}=await import("../onnx.js");
    analysis=analyzeOnnxModel(bytes,files[0].name);artifactHash=await searchDigest(bytes);
  }else if(files.length===1&&/\.tflite$/i.test(files[0].name)){
    if(files[0].size>512*1024*1024)throw Error('TFLite Search input exceeds 512 MiB; use the CLI.');
    onStatus('Reading the TFLite graph locally and hashing the complete file…');
    const bytes=new Uint8Array(await files[0].arrayBuffer()),wasm=await initializeNumericalWasm();
    analysis=wasm.analyze_tflite_for_target(bytes,files[0].name,'android_mid_a55');
    artifactHash=await searchDigest(bytes);
  }else
  if(files.length===1&&/\.(?:safetensors|gguf)$/i.test(files[0].name)){
    const {readMetadataModelFile}=await import('./metadata-model-adapters.js');
    const format=files[0].name.toLowerCase().endsWith('.gguf')?'gguf':'safetensors';
    ({analysis}=await readMetadataModelFile(files[0],format,{scanMode:'structure'}));
  }else if(files.some(f=>f.name.endsWith('.safetensors'))){
    const {inspectArtifactBundle}=await import('./artifact-bundle.js');
    const {readMetadataModelFile}=await import('./metadata-model-adapters.js');
    const plan=await inspectArtifactBundle(files);
    if(plan.format!=='safetensors')throw Error('Search package input requires SafeTensors.');
    const tensors=[],seen=new Set(),paths=new Set(plan.shards.map(s=>s.path));
    if([...plan.entries.keys()].some(p=>p.endsWith('.safetensors')&&!paths.has(p)))throw Error('Selection contains a SafeTensors file not bound by the shard index.');
    for(const shard of plan.shards){
      onStatus(`Reading local shard header ${tensors.length ? 'and checking tensor bindings' : ''}…`);
      const parsed=await readMetadataModelFile(shard.file,'safetensors',{scanMode:'structure'});
      for(const tensor of parsed.analysis.tensors){
        if(seen.has(tensor.name))throw Error('Duplicate tensor name across selected shards.');seen.add(tensor.name);
        if(plan.manifest&&`${plan.root}${plan.manifest.weight_map[tensor.name]}`!==shard.path)throw Error('A tensor is not bound to its actual shard by the selected index.');
        tensors.push({...tensor,shard_path:shard.path});
      }
    }
    if(plan.tensorNames?.some(name=>!seen.has(name)))throw Error('The selected shards omit tensors declared by the index.');
    analysis={tensors,configuration:plan.config||{}};
  }else{
    throw Error('Choose ONNX, TFLite, SafeTensors, GGUF, a SafeTensors package with its index, or DEEPBOM JSON. For other formats, export Artifact IR from the workspace first.');
  }
  const profile=buildSearchProfile({identity:{label:files.length===1?files[0].name:`Local package (${files.length} files)`,local:true,...(artifactHash?{artifact_sha256:artifactHash}:{})},tensors:analysis.tensors,
    graph:graphFromAnalysis(analysis),configuration:analysis.configuration||{},scope:{local:true,source:artifactHash?'local_graph_structure_and_file_hash':'local_header_inspection',selected_files:files.map(f=>({name:f.name,bytes:f.size})),structure:artifactHash?'complete serialized graph file parsed; tensor values are compared only by the separate weight-lineage verifier':'selected file headers only; include every shard and its index for a package',payload_status:'not_scanned',model_execution:false}});
  return profile;
}
