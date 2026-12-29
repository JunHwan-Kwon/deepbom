import {browserAssetUrl} from './browser-asset-url.js';
// Independent validation runs when its panel is visible, never on the UI thread.
export function witnessVerifier(){
 let cancel=()=>{};
 return {cancel:()=>cancel(),run(analysis,kind='input',modelBytes=null){
  cancel();return new Promise((resolve,reject)=>{
   let worker,timer;
   const finish=(error,result)=>{clearTimeout(timer);worker?.terminate();cancel=()=>{};error?reject(error):resolve(result);};
   cancel=()=>finish(new Error('Verification superseded.'));
   try{
    worker=new Worker(browserAssetUrl('./lib/witness-verification-worker.js','./witness-verification-worker.js',import.meta.url),{type:'module'});
    timer=setTimeout(()=>finish(new Error('Verification timed out. Reload the workspace to retry.')),120000);
    worker.onmessage=({data})=>finish(data.error?new Error(data.error):null,data.result);
    worker.onerror=e=>finish(new Error(e.message||'Verification worker failed.'));
    const payload={};for(const key of ['ops','tensors','accumulator_atlas','requantization_fidelity','input_tensor_indices','input_counterexample','preprocessing_realizability','accumulator_reachability','numerical_abi_propagation'])payload[key]=analysis[key];
    worker.postMessage({analysis:payload,kind,modelBytes});
   }catch(error){finish(error);}
  });
 }};
}
