import {mkdir,readFile,readdir,writeFile} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {ledgerLeaf,ledgerRoot,verifyTrustedLibraryCheckpoint} from '../web/lib/library-ledger.js';
import {LIBRARY_REGISTRY_SHA256} from '../web/lib/library-trust-anchor.js';
export async function witnessCheckpoints({directory,fetchImpl=fetch,origin='https://deepbom.org',registry,registrySha256=LIBRARY_REGISTRY_SHA256}={}){
 registry??=JSON.parse(await readFile('web/.well-known/deepbom-signing-keys.json','utf8'));
 const get=async path=>{const response=await fetchImpl(origin+'/api/library'+path,{signal:AbortSignal.timeout(30000),cache:'no-store'});if(!response.ok)throw Error(`Library witness request failed (${response.status}).`);return response.json();};
 const apiKey=await get('/key');if((await verifyTrustedLibraryCheckpoint(null,apiKey,registry,{registrySha256})).verified===false)throw Error('Unregistered API signing key.');
 await mkdir(directory,{recursive:true});const existing=(await readdir(directory)).filter(n=>/^\d+\.json$/.test(n));
 let cursor=0,previous=null,added=0;const seen=new Set();
 for(let page=0;page<1000;page++){
  const {checkpoints}=await get('/checkpoints?after='+cursor);if(!Array.isArray(checkpoints))throw Error('Invalid checkpoint page.');
  if(!checkpoints.length)break;
  for(const checkpoint of checkpoints){
   const candidates=registry.keys.filter(k=>k.signer_class==='LIBRARY_CHECKPOINT_KEY').map(k=>({kty:k.public_jwk.kty,crv:k.public_jwk.crv,x:k.public_jwk.x,y:k.public_jwk.y,ext:true,key_ops:['verify']}));
   const key=candidates.find(k=>sha256TextHex(canonicalJson(k))===checkpoint.key_sha256);
   if(!key||(await verifyTrustedLibraryCheckpoint(checkpoint,key,registry,{registrySha256})).verified!==true)throw Error('Untrusted checkpoint signature.');
   if(checkpoint.first_sequence!==cursor+1||!Number.isSafeInteger(checkpoint.last_sequence)||checkpoint.last_sequence<checkpoint.first_sequence||checkpoint.event_count!==checkpoint.last_sequence-checkpoint.first_sequence+1||checkpoint.previous_checkpoint_sha256!==previous)throw Error('Checkpoint continuity mismatch.');
   const name=String(checkpoint.last_sequence)+'.json',bytes=canonicalJson(checkpoint)+'\n';seen.add(name);
   if(existing.includes(name)){if(await readFile(join(directory,name),'utf8')!==bytes)throw Error('Previously witnessed checkpoint was rewritten.');}
   else{
    let sequence=cursor;const leaves=[];
    while(sequence<checkpoint.last_sequence){const data=await get('/ledger?after='+sequence);if(!data.events?.length)throw Error('Missing checkpoint events.');for(const row of data.events){if(row.sequence>checkpoint.last_sequence)break;if(row.sequence!==sequence+1||ledgerLeaf(row.event)!==row.event_sha256)throw Error('Event continuity or digest mismatch.');leaves.push(row.event_sha256);sequence=row.sequence;}}
    if(ledgerRoot(leaves)!==checkpoint.merkle_root)throw Error('Checkpoint event-root mismatch.');
    await writeFile(join(directory,name),bytes,{flag:'wx'});added++;
   }
   cursor=checkpoint.last_sequence;previous=sha256TextHex(canonicalJson(checkpoint));
  }
  if(page===999)throw Error('Checkpoint pagination limit reached.');
 }
 if(existing.some(n=>!seen.has(n)))throw Error('Previously witnessed history is absent from the service.');
 return {added,last_sequence:cursor};
}
if(process.argv[1]&&resolve(process.argv[1])===resolve(new URL(import.meta.url).pathname)){
 if(!process.argv[2])throw Error('Provide a witness archive directory.');
 console.log(JSON.stringify(await witnessCheckpoints({directory:resolve(process.argv[2])})));
}
