import {browserAssetUrl} from './browser-asset-url.js';
import {downloadBlob} from './download.js';
// Analysis remains in the established pipeline. Only existing evidence is projected.
export function attachReviewerDownload(button,getDocuments,onStatus=()=>{}){
 if(!button)return;
 button.addEventListener('click',async()=>{
  if(button.disabled)return;const label=button.textContent;button.disabled=true;button.textContent='Preparing attachment…';let worker,workerUrl;
  try{
   const documents=await getDocuments();if(!documents?.length)throw Error('Complete an analysis or comparison first.');
   const result=await new Promise((resolve,reject)=>{
    const remoteEntry=globalThis.__deepbomReviewerWorkerUrl;
    const entry=remoteEntry||browserAssetUrl('./lib/reviewer-worker.js','./reviewer-worker.js',import.meta.url);
    // Embedded hosts create the Worker locally; its reviewed bundle and WASM
    // are fetched from the same public origin as the comparison panel.
    if(remoteEntry)workerUrl=URL.createObjectURL(new Blob([`import ${JSON.stringify(String(entry))};`],{type:'text/javascript'}));
    worker=new Worker(workerUrl||entry,{type:'module'});
    worker.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data);
    worker.onerror=()=>reject(Error('The local reviewer could not finish.'));
    worker.postMessage({id:1,files:documents.map((document,i)=>({name:'evidence-'+(i+1)+'.json',text:JSON.stringify(document)}))});
   });
   const {reviewBundle}=await import('./reviewer-exports.js');
   const blob=await reviewBundle(result.record,result.documents);downloadBlob('deepbom-review-'+result.record.record_sha256.slice(0,12)+'.zip',blob);
   onStatus('Technical attachment prepared: source evidence, Word, Excel, HTML and CSV. Organization review remains required.');
  }catch(error){onStatus(error.message);}finally{worker?.terminate();if(workerUrl)URL.revokeObjectURL(workerUrl);button.disabled=false;button.textContent=label;}
 });
}
