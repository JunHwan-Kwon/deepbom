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
      const result=await weightLineageBom(current.receipt,current.analysis,{format:data.format,byteLength:current.bytes});
      self.postMessage({id:data.id,result:new Blob([JSON.stringify(result,null,2)],{type:'application/json'})});return;
    }
    current=null;
    const {baseline,candidate,method,foldBatchNorm}=data;
    for(const file of [baseline,candidate])if(!file||!file.name.toLowerCase().endsWith('.onnx')||file.size>512*1024*1024)throw Error('Choose two ONNX files, each at most 512 MiB. For larger packages use the CLI.');
    self.postMessage({id:data.id,progress:'Reading both model files locally. No files are uploaded.'});
    await initializeNumericalWasm();
    const [a,b]=await Promise.all([baseline.arrayBuffer(),candidate.arrayBuffer()]);
    const ba=analyzeOnnxModel(new Uint8Array(a),baseline.name),ca=analyzeOnnxModel(new Uint8Array(b),candidate.name);
    let last=0;
    const receipt=await verifyWeightLineage({baselineSource:new Uint8Array(a),candidateSource:new Uint8Array(b),baselineAnalysis:ba,candidateAnalysis:ca,method,foldBatchNorm,
      onProgress:({completed,total})=>{if(performance.now()-last>250){last=performance.now();self.postMessage({id:data.id,progress:'Compared '+completed+' of '+total+' candidate initializer records…'});}}});
    ca.model_sha256=receipt.candidate.sha256;current={receipt,analysis:ca,bytes:candidate.size};
    self.postMessage({id:data.id,result:receipt});
  }catch(e){self.postMessage({id:data.id,error:e.message||'Lineage verification failed.'});}
  finally{busy=false;}
};
