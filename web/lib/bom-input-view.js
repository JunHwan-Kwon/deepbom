import {downloadBlob} from './download.js';
// Load the pinned validators only when declarations are used.
const api=()=>import('./bom-input.js');
export function createBomInputController({elements,getEnvelope,buildDocument,ensureHash,isReady,onStatus}){
 let input=null,error=null,revision=0;
 const status=message=>{if(elements.bomInputStatus)elements.bomInputStatus.textContent=message;};
 const report=e=>{error=e.message;render();onStatus?.(error,'error');};
 elements.bomInputChoose?.addEventListener('click',()=>elements.bomInputFile.click());
 elements.bomInputTemplate?.addEventListener('click',async()=>{
  try{if(!isReady())throw Error('Audit an artifact first');await ensureHash();const {bomInputTemplate}=await api();const standard=elements.bomInputStandard.value;
   downloadBlob(`deepbom-${standard}-input.json`,new Blob([JSON.stringify(bomInputTemplate(getEnvelope(),standard),null,2)+'\n'],{type:'application/json'}));
  }catch(e){onStatus?.(e.message,'error');status(e.message);}
 });
 async function loadInput(value){
  const turn=++revision;input=null;error='Declaration validation is pending';
  if(value==null){error=null;render();return false;}
  status('Validating declaration input…');
  try{
   if(!isReady())throw Error('Audit an artifact first');
   const {BOM_INPUT_LIMIT,parseBomInput,bindBomInput,applyBomInput}=await api();
   if(typeof value?.text==='function'){if(value.size>BOM_INPUT_LIMIT)throw Error('BOM input exceeds 2 MiB');value=await value.text();}
   await ensureHash();const candidate=parseBomInput(value);const envelope=getEnvelope();
   bindBomInput(candidate,envelope,candidate.standard);
   const doc=await buildDocument(candidate.standard,candidate);
   applyBomInput(doc,candidate,envelope);
   // The artifact or selected file may have changed during asynchronous validation.
   bindBomInput(candidate,getEnvelope(),candidate.standard);if(turn!==revision)return;
   input=candidate;error=null;elements.bomInputStandard.value=input.standard;render();return true;
  }catch(e){if(turn===revision)report(e);return false;}
 }
 elements.bomInputFile?.addEventListener('change',()=>loadInput(elements.bomInputFile.files?.[0]));
 elements.bomInputProfile?.addEventListener('click',async()=>{
  try{if(!isReady())throw Error('Audit an artifact first');await ensureHash();const {bomInputTemplate}=await api();const {bomSourceProfile}=await import('./bom-authoring-source.js');
   downloadBlob('SOURCES.md',new Blob([bomSourceProfile(bomInputTemplate(getEnvelope(),elements.bomInputStandard.value))],{type:'text/markdown'}));
  }catch(e){onStatus?.(e.message,'error');status(e.message);}
 });
 elements.bomInputClear?.addEventListener('click',()=>{revision++;input=null;error=null;elements.bomInputFile.value='';render();});
 function render(){
  if(elements.bomInputTemplate)elements.bomInputTemplate.disabled=!isReady();
  if(elements.bomInputProfile)elements.bomInputProfile.disabled=!isReady();
  if(elements.bomInputFile)elements.bomInputFile.disabled=!isReady();
  if(elements.bomInputChoose)elements.bomInputChoose.disabled=!isReady();
  if(elements.bomInputClear)elements.bomInputClear.disabled=!input&&!error;
  if(error){status(error);return;}
  if(input){let matches=false;try{const env=getEnvelope();matches=env.identity.sha256===input.artifact_sha256&&(env.artifact_set?.artifact_set_sha256||null)===input.artifact_set_sha256;}catch{}
   status(matches?`Ready: ${input.standard} · ${input.source.name} · declared, unverified`:'Artifact changed. Import a matching declaration or clear this input.');
  }else status('No declaration loaded. Download a template for the current artifact.');
 }
 async function exportDocument(standard){
  if(error)throw Error(error);if(!input)return buildDocument(standard,null);
  const {bindBomInput,applyBomInput}=await api();const envelope=getEnvelope();bindBomInput(input,envelope,standard);
  return applyBomInput(await buildDocument(standard,input),input,envelope);
 }
 return {render,exportDocument,loadInput,hasInput:()=>Boolean(input||error)};
}
