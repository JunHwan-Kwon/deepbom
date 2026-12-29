import {hfFileUrl,hfSafePath,readBoundedResponse} from './huggingface-input.js';
import {sha256Hex} from './hash.js';
const LIMIT=512*1024*1024;
export function publicArtifactSource(model){
 const d=model?.evidence?.source_descriptor;
 if(!d||d.access!=='anonymous_public'||!/^([a-f0-9]{64})$/.test(d.artifact_sha256)||!Number.isSafeInteger(d.size_bytes)||d.size_bytes<=0)return null;
 let url;
 if(/^samples\/[a-zA-Z0-9_.-]+\.(tflite|onnx|gguf|safetensors)$/.test(d.source_download||''))url='/web/'+d.source_download;
 else if(/^[a-f0-9]{40}$/.test(d.revision)&&/^[\w.-]+\/[\w.-]+$/.test(d.repository)){
  try{hfSafePath(d.path);url=hfFileUrl(d.repository,d.revision,d.path);}catch{return null;}
 }else return null;
 return {url,bytes:d.size_bytes,sha256:d.artifact_sha256,name:d.path.split('/').at(-1),revision:d.revision};
}
export async function acquirePublicArtifact(source,{signal,onProgress,fetchImpl=fetch}={}){
 if(source.bytes>LIMIT)throw Error('This public file exceeds the 512 MiB browser comparison limit. Use the CLI.');
 const response=await fetchImpl(source.url,{credentials:'omit',referrerPolicy:'no-referrer',signal});
 const bytes=await readBoundedResponse(response,Math.min(source.bytes,LIMIT),{signal,total:source.bytes,onProgress});
 if(bytes.length!==source.bytes||await sha256Hex(bytes)!==source.sha256)throw Error('Downloaded bytes do not match the catalog file identity. Comparison was not started.');
 signal?.throwIfAborted();return new File([bytes],source.name,{type:'application/octet-stream'});
}
export function mountPublicPairDownload(root,models,onFiles,onStatus=()=>{}){
 const sources=models.map(publicArtifactSource);if(sources.some(s=>!s))return ()=>{};
 const total=sources.reduce((n,s)=>n+s.bytes,0),button=document.createElement('button'),note=document.createElement('p'),cancel=document.createElement('button'),consent=document.createElement('label'),check=document.createElement('input');
 note.className='note';note.setAttribute('role','status');button.type=cancel.type='button';button.textContent=`Use public files · download ${(total/1048576).toFixed(1)} MiB`;cancel.textContent='Cancel download';cancel.hidden=true;
 note.textContent='Downloads the recorded revisions, verifies both SHA-256 hashes, then prepares local comparison. Model code is not executed. Review the automatic procedure plan before running it.';
 check.type='checkbox';consent.append(check,document.createTextNode(` Download ${(total/1048576).toFixed(1)} MiB into browser memory.`));consent.hidden=total<100*1048576;
 if(total>LIMIT){button.disabled=true;note.textContent='This pair exceeds the 512 MiB combined browser download limit. Use the pinned publisher files with the CLI.';}else if(!consent.hidden)button.disabled=true;
 check.onchange=()=>{button.disabled=!check.checked;};root.append(note,consent,button,cancel);let controller=null,disposed=false;
 cancel.onclick=()=>controller?.abort();button.onclick=async()=>{
  if(controller)return;controller=new AbortController();button.disabled=true;cancel.hidden=false;check.disabled=true;
  try{const files=[];for(const [i,source]of sources.entries()){note.textContent=`Downloading ${i===0?'query':'candidate'}: ${source.name} (${(source.bytes/1048576).toFixed(1)} MiB)…`;onStatus(note.textContent);files.push(await acquirePublicArtifact(source,{signal:controller.signal,onProgress:({loaded})=>{if(Number.isFinite(loaded))note.textContent=`Downloading ${source.name}: ${(loaded/1048576).toFixed(1)} / ${(source.bytes/1048576).toFixed(1)} MiB…`;}}));}
   if(disposed)return;await onFiles(...files);note.textContent='Both file hashes verified. Preparing the local comparison below; review the direction and procedures when ready.';
  }catch(e){if(!disposed){note.textContent=controller.signal.aborted?'Download cancelled.':`Public files could not load: ${e.message} You can still select downloaded files below.`;onStatus(note.textContent);}}
  finally{controller=null;if(!disposed){button.disabled=false;cancel.hidden=true;check.disabled=false;}}
 };return ()=>{disposed=true;controller?.abort();};
}
