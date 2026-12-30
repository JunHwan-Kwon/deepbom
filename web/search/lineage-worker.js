import {comparisonChanges} from '/web/lib/comparison-changes.js';
import {inputDriftRuntimeContract} from '/web/lib/input-drift.js';
import {buildConversionReview} from '/web/lib/conversion-review.js';
import {comparisonProcedurePlan,comparisonPreflight,procedureOutcome,procedureWarning} from '/web/lib/comparison-procedures.js';
import {assessLineagePolicy} from '/web/lib/lineage-policy.js';
import {initializeNumericalWasm} from '/web/lib/numerical-wasm.js';
import {analyzeOnnxModel} from '/web/onnx.js';
import {verifyWeightLineage} from '/web/lib/weight-lineage.js';
import {ANALYZER_SEMANTIC_VERSION} from '/web/lib/app-config.js';
import {ANALYZER_BUILD_COMMIT,ANALYZER_BUILD_SOURCE_STATE,ANALYZER_BUNDLE_CONTENT_SHA256,RULEPACK_SHA256} from '/web/lib/build-metadata.js';
let current=null,prepared=null,busy=false;
async function prepare(data){
 const {baseline,candidate}=data;
 for(const file of [baseline,candidate])if(!file||!file.size||!/\.(onnx|tflite|safetensors|gguf)$/i.test(file.name)||file.size>512*1024*1024)throw Error('Choose ONNX, TFLite, SafeTensors or GGUF files, each at most 512 MiB. For larger packages use the CLI.');
 const progress=(completed,text)=>self.postMessage({id:data.id,progress:`Preparation ${completed+1}/4 · ${text}`,completed,total:4});
 progress(0,'Loading the local analysis engine…');
 await initializeNumericalWasm();
 const bytes=async file=>/\.(onnx|tflite)$/i.test(file.name)?new Uint8Array(await file.arrayBuffer()):file;
 const [a,b]=await Promise.all([bytes(baseline),bytes(candidate)]);
 const parse=async(file,bytes)=>{try{
  const format=file.name.split('.').at(-1).toLowerCase();
  if(format==='onnx')return analyzeOnnxModel(new Uint8Array(bytes),file.name);
  if(format==='tflite')return (await initializeNumericalWasm()).analyze_tflite_for_target(new Uint8Array(bytes),file.name,'android_mid_a55');
  const {readMetadataModelFile}=await import('/web/lib/metadata-model-adapters.js');
  return (await readMetadataModelFile(file,format,{scanMode:'structure'})).analysis;
 }catch(error){throw Object.assign(new Error(error?.message||String(error)),{fileRole:file===baseline?'reference':'deployment'});}};
 progress(1,`Reading reference: ${baseline.name}…`);const ba=await parse(baseline,a);
 progress(2,`Reading deployment: ${candidate.name}…`);const ca=await parse(candidate,b);
 progress(3,'Checking structures, interfaces and stored precision…');
 return {a,b,ba,ca,bytes:candidate.size,plan:{...comparisonProcedurePlan(ba,ca),preflight:comparisonPreflight(ba,ca)}};
}
self.onmessage=async({data})=>{
 if(busy){self.postMessage({id:data.id,error:'A lineage operation is already running.'});return;}
 busy=true;
 try{
  if(data.operation==='export'){
   if(!current)throw Error('Run a comparison first.');
   const entry=current.entries[data.index||0];if(!entry)throw Error('Select a completed procedure.');
   const {weightLineageBom}=await import('/web/lib/weight-lineage-bom.js');
   const result=await weightLineageBom(entry.receipt,current.analysis,{format:data.format,byteLength:current.bytes,policy:entry.policy});
   self.postMessage({id:data.id,result:new Blob([JSON.stringify(result,null,2)],{type:'application/json'})});return;
  }
  current=null;
  if(data.operation==='inspect'){
   prepared=null;prepared=await prepare(data);self.postMessage({id:data.id,result:prepared.plan});return;
  }
  prepared ||= await prepare(data);
  const {a,b,ba,ca,bytes,plan}=prepared;
  const {method,policyId,biasMethod,foldBatchNorm,declarationFile,mappingFile,controlsFile,importanceFile}=data;
  const json=async file=>{if(!file)return null;if(file.size>2*1024*1024)throw Error('Sidecar exceeds 2 MiB.');const {parseStrictJson}=await import('/web/lib/metadata-model-adapters.js');return parseStrictJson(await file.text(),file.name);};
  const controls=await json(controlsFile),declaration=await json(declarationFile),mapping=await json(mappingFile)||[];
  const methods=method==='auto'?plan.methods:[method],entries=[];
  for(const [index,procedure]of methods.entries()){
   let last=0;
   self.postMessage({id:data.id,progress:`Procedure ${index+1}/${methods.length}: ${procedure}…`});
   const receipt=await verifyWeightLineage({baselineSource:a,candidateSource:b,importanceSource:procedure==='gguf_scalar_production'?importanceFile||null:null,baselineAnalysis:ba,candidateAnalysis:ca,method:procedure,biasMethod,foldBatchNorm,declaration,mapping,controls,
    onProgress:({phase,completed,total})=>{if(performance.now()-last>250){last=performance.now();self.postMessage({id:data.id,progress:`Procedure ${index+1}/${methods.length} · `+(phase==='identity'?'Checking file identities…':'Compared '+completed+' of '+total+(['values','weight_values'].includes(phase)?' values in this tensor…':' candidate records…')),completed,total});}}});
   const policy=policyId?assessLineagePolicy(receipt,policyId):null;
   entries.push({receipt,policy,review:buildConversionReview({receipt,policy,baselineAnalysis:ba,candidateAnalysis:ca})});
  }
  self.postMessage({id:data.id,progress:'Summarizing interfaces, graph differences and allowed-change evidence…'});
  ba.model_sha256=entries[0].receipt.baseline.sha256;ca.model_sha256=entries[0].receipt.candidate.sha256;
  const changes=comparisonChanges({baselineAnalysis:ba,candidateAnalysis:ca,baselineBytes:a instanceof Uint8Array?a:null,candidateBytes:b instanceof Uint8Array?b:null,receipt:entries[0].receipt});
  const context={changes,example:data.example||null,allowed_change:data.changeScope||'any',schema:'deepbom.comparison_session.v1',created_at:new Date().toISOString(),analyzer_version:ANALYZER_SEMANTIC_VERSION,
   build_commit:ANALYZER_BUILD_COMMIT,source_state:ANALYZER_BUILD_SOURCE_STATE,bundle_sha256:ANALYZER_BUNDLE_CONTENT_SHA256,rulepack_sha256:RULEPACK_SHA256,mode:method==='auto'?'storage_planned':'manual',
   plan,warning:[...(plan.preflight?.warnings||[]),procedureWarning(plan,method)].filter(Boolean).join(' '),outcomes:entries.map(e=>procedureOutcome(e.receipt,e.policy)),
   interpretation:'Procedures are hypotheses, not identified producer history. Each policy applies to its own receipt; a matching procedure is not automatic release approval.'};
  current={entries,analysis:ca,bytes};
  self.postMessage({id:data.id,result:{entries,context,runtime:{reference:inputDriftRuntimeContract(ba),deployment:inputDriftRuntimeContract(ca)}}});
 }catch(e){self.postMessage({id:data.id,error:e.message||'Lineage verification failed.',fileRole:e.fileRole||null});}
 finally{busy=false;}
};
