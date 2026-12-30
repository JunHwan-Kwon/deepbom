import {beginArtifactSelection,isCurrentArtifactSelection} from './paired-file-entry.js';
export async function loadComparisonExample(id,loadApp){
 await loadApp();
 const entry=document.getElementById('artifactEntry'),status=document.getElementById('homeSearchStatus');
 if(entry.dataset.phase==='running')throw Error('Wait for the active analysis to finish.');
 const ticket=beginArtifactSelection(),root='/web/samples/model-changes/';
 status.textContent='Loading a small, reproducible comparison example…';
 const response=await fetch(root+'manifest.json');if(!response.ok)throw Error('Comparison examples could not load.');
 const manifest=await response.json(),example=manifest.examples.find(e=>e.id===id);
 if(!example)throw Error('Unknown comparison example.');
 const files=await Promise.all([example.reference,example.candidate].map(async name=>{
  const record=manifest.files[name];if(!/^[\w.-]+$/.test(name)||!record||record.bytes>65536)throw Error('Invalid example file record.');
  const response=await fetch(root+name);if(!response.ok)throw Error('Example file could not load.');
  const bytes=await response.arrayBuffer(),hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
  if(bytes.byteLength!==record.bytes||hash!==record.sha256)throw Error('Example identity did not match its published record. Reload before retrying.');
  return new File([bytes],name,{type:'application/octet-stream'});
 }));
 if(!isCurrentArtifactSelection(ticket))return;
 const handled=!entry.dispatchEvent(new CustomEvent('comparison-example',{cancelable:true,detail:{files,method:example.method,changeScope:example.allowed_change,example:{title:example.title,description:example.description,origin:manifest.origin}}}));
 if(!handled)throw Error('The comparison workspace is not ready.');
 status.textContent='Synthetic teaching example · '+example.description;
 document.getElementById('runAudit').click();
}
