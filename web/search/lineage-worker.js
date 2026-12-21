import {buildConversionReview} from '/web/lib/conversion-review.js';
import {assessLineagePolicy} from '/web/lib/lineage-policy.js';
import {initializeNumericalWasm} from '/web/lib/numerical-wasm.js';
import {analyzeOnnxModel} from '/web/onnx.js';
import {verifyWeightLineage} from '/web/lib/weight-lineage.js';
let current=null,busy=false;
self.onmessage=async({data})=>{
  if(busy){self.postMessage({id:data.id,error:'A lineage operation is already running.'});return;}
  busy=true;
  try{
    if(data.operation==='export'){
      if(!current)throw Error('Run a comparison first.');
      const {weightLineageBom}=await import('/web/lib/weight-lineage-bom.js');
      const result=await weightLineageBom(current.receipt,current.analysis,{format:data.format,byteLength:current.bytes,policy:current.policy});
      self.postMessage({id:data.id,result:new Blob([JSON.stringify(result,null,2)],{type:'application/json'})});return;
    }
    current=null;
    const {baseline,candidate,method,policyId,biasMethod,foldBatchNorm,declarationFile,mappingFile,controlsFile,importanceFile}=data;
    for(const file of [baseline,candidate])if(!file||!/\.(onnx|tflite|safetensors|gguf)$/i.test(file.name)||file.size>512*1024*1024)throw Error('Choose ONNX, TFLite, SafeTensors or GGUF files, each at most 512 MiB. For larger packages use the CLI.');
    self.postMessage({id:data.id,progress:'Reading both model files locally. No files are uploaded.'});
    self.postMessage({id:data.id,progress:'Loading the local analysis engine…'});
    await initializeNumericalWasm();
    self.postMessage({id:data.id,progress:'Reading the selected model files locally…'});
    const bytes=async file=>/\.(onnx|tflite)$/i.test(file.name)?new Uint8Array(await file.arrayBuffer()):file;
    const [a,b]=await Promise.all([bytes(baseline),bytes(candidate)]);
    const parse=async(file,bytes)=>{try{
      const format=file.name.split('.').at(-1).toLowerCase();
      if(format==='onnx')return analyzeOnnxModel(new Uint8Array(bytes),file.name);
      if(format==='tflite')return (await initializeNumericalWasm()).analyze_tflite_for_target(new Uint8Array(bytes),file.name,'android_mid_a55');
      const {readMetadataModelFile}=await import('/web/lib/metadata-model-adapters.js');
      return (await readMetadataModelFile(file,format,{scanMode:'structure'})).analysis;
    }catch(error){throw Object.assign(new Error(error?.message||String(error)),{fileRole:file===baseline?'reference':'deployment'});}};
    const [ba,ca]=await Promise.all([parse(baseline,a),parse(candidate,b)]);
    const json=async file=>{if(!file)return null;if(file.size>2*1024*1024)throw Error('Sidecar exceeds 2 MiB.');const {parseStrictJson}=await import('/web/lib/metadata-model-adapters.js');return parseStrictJson(await file.text(),file.name);};
    const controls=await json(controlsFile),declaration=await json(declarationFile),mapping=await json(mappingFile)||[];
    let last=0;
    const receipt=await verifyWeightLineage({baselineSource:a,candidateSource:b,importanceSource:importanceFile||null,baselineAnalysis:ba,candidateAnalysis:ca,method,biasMethod,foldBatchNorm,declaration,mapping,controls,
      onProgress:({phase,completed,total})=>{if(performance.now()-last>250){last=performance.now();self.postMessage({id:data.id,progress:phase==='identity'?'Verifying both file hashes: '+Math.floor(completed/1048576)+' / '+Math.ceil(total/1048576)+' MiB…':'Compared '+completed+' of '+total+(['values','weight_values'].includes(phase)?' values in the current tensor…':' candidate initializer records…'),completed,total});}}});
    const policy=policyId?assessLineagePolicy(receipt,policyId):null;
    ca.model_sha256=receipt.candidate.sha256;current={receipt,policy,analysis:ca,bytes:candidate.size};
    const review=buildConversionReview({receipt,policy,baselineAnalysis:ba,candidateAnalysis:ca});
    self.postMessage({id:data.id,result:{receipt,policy,review}});
  }catch(e){self.postMessage({id:data.id,error:e.message||'Lineage verification failed.',fileRole:e.fileRole||null});}
  finally{busy=false;}
};
