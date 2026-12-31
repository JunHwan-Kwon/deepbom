import {verifyTrustedLibraryCheckpoint,ledgerLeaf} from './library-ledger.js';
import {LIBRARY_REGISTRY_SHA256,LIBRARY_REGISTRY_SOURCE} from './library-trust-anchor.js';
if(typeof document!=='undefined'){
 document.getElementById('load-ledger').onclick=async e=>{
  const button=e.currentTarget,status=document.getElementById('ledger-status');button.disabled=true;status.dataset.verified='pending';
  try{
   const [r,k,registryResponse]=await Promise.all([fetch('/api/library/ledger'),fetch('/api/library/key'),fetch('/.well-known/deepbom-signing-keys.json',{cache:'no-cache'})]);
   if(!r.ok)throw Error('The event ledger is unavailable.');
   const data=await r.json();document.getElementById('ledger-output').textContent=JSON.stringify(data,null,2);
   if(!k.ok)throw Error('Event records are available, but checkpoint signing is not configured. No signed checkpoint has been verified.');
   if(!registryResponse.ok)throw Error('The registered library key is unavailable. No checkpoint has been verified.');
   for(const row of data.events)if(ledgerLeaf(row.event)!==row.event_sha256)throw Error('An event content digest does not match.');
   const result=await verifyTrustedLibraryCheckpoint(data.checkpoint,await k.json(),await registryResponse.json(),{registrySha256:LIBRARY_REGISTRY_SHA256});
   status.dataset.verified=String(result.verified===true);status.textContent=result.reason;
   const link=document.createElement('a');link.href=LIBRARY_REGISTRY_SOURCE;link.textContent=' Version-controlled trust anchor';status.append(link);
  }catch(error){status.dataset.verified='false';status.textContent=error.message;}finally{button.disabled=false;}
 };
}
