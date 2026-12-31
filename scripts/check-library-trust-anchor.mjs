import assert from 'node:assert/strict';
import {readFile,mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {publicJwkThumbprint} from '../web/lib/signing-key-trust.js';
import {LIBRARY_REGISTRY_SHA256} from '../web/lib/library-trust-anchor.js';
import {LEDGER_DOMAIN,ledgerLeaf,ledgerRoot,verifyTrustedLibraryCheckpoint} from '../web/lib/library-ledger.js';
import {witnessCheckpoints} from './witness-library-checkpoints.mjs';
const registry=JSON.parse(await readFile('web/.well-known/deepbom-signing-keys.json','utf8'));
assert.equal(sha256TextHex(canonicalJson(registry)),LIBRARY_REGISTRY_SHA256,'Regenerate the reviewed registry anchor after an intentional key change.');
const pair=await crypto.subtle.generateKey({name:'ECDSA',namedCurve:'P-256'},true,['sign','verify']),publicKey=await crypto.subtle.exportKey('jwk',pair.publicKey);
const testRegistry=structuredClone(registry),key=testRegistry.keys.find(k=>k.signer_class==='LIBRARY_CHECKPOINT_KEY');
key.public_jwk={kty:publicKey.kty,crv:publicKey.crv,x:publicKey.x,y:publicKey.y};key.rfc7638_thumbprint_sha256=publicJwkThumbprint(publicKey);key.valid_from='2020-01-01T00:00:00Z';
const pin=sha256TextHex(canonicalJson(testRegistry)),event={status:'submitted',entry_id:'test'},body={schema:'deepbom.library_checkpoint.v1',first_sequence:1,last_sequence:1,event_count:1,merkle_root:ledgerRoot([ledgerLeaf(event)]),previous_checkpoint_sha256:null,key_sha256:sha256TextHex(canonicalJson(publicKey)),created_at:new Date().toISOString()};
const signature=Buffer.from(await crypto.subtle.sign({name:'ECDSA',hash:'SHA-256'},pair.privateKey,new TextEncoder().encode(LEDGER_DOMAIN+canonicalJson(body)))).toString('base64');
const checkpoint={...body,signature:{algorithm:'ES256',value:signature}};
assert.equal((await verifyTrustedLibraryCheckpoint(checkpoint,publicKey,testRegistry,{registrySha256:pin})).verified,true);
assert.equal((await verifyTrustedLibraryCheckpoint(null,publicKey,testRegistry,{registrySha256:pin})).verified,null);
const foreign=await crypto.subtle.generateKey({name:'ECDSA',namedCurve:'P-256'},true,['sign','verify']),foreignKey=await crypto.subtle.exportKey('jwk',foreign.publicKey);
assert.equal((await verifyTrustedLibraryCheckpoint(checkpoint,foreignKey,testRegistry,{registrySha256:pin})).verified,false,'API key substitution');
assert.equal((await verifyTrustedLibraryCheckpoint(checkpoint,publicKey,testRegistry,{registrySha256:LIBRARY_REGISTRY_SHA256})).verified,false,'registry substitution');
assert.equal((await verifyTrustedLibraryCheckpoint({...checkpoint,event_count:9},publicKey,testRegistry,{registrySha256:pin})).verified,false,'changed checkpoint');
const revoked=structuredClone(testRegistry);revoked.keys.find(k=>k.signer_class==='LIBRARY_CHECKPOINT_KEY').status='revoked';revoked.keys.find(k=>k.signer_class==='LIBRARY_CHECKPOINT_KEY').revoked_at=new Date().toISOString();assert.equal((await verifyTrustedLibraryCheckpoint(checkpoint,publicKey,revoked,{registrySha256:sha256TextHex(canonicalJson(revoked))})).verified,false);
const directory=await mkdtemp(join(tmpdir(),'deepbom-witness-'));let rewrite=false,rollback=false;
const fetchImpl=async url=>new Response(JSON.stringify(url.endsWith('/key')?publicKey:url.includes('/checkpoints')?{checkpoints:!rollback&&url.endsWith('after=0')?[checkpoint]:[]}:{events:[{sequence:1,event,event_sha256:rewrite?'0'.repeat(64):ledgerLeaf(event)}]}));
try{
 assert.deepEqual(await witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl}),{added:1,last_sequence:1});
 assert.equal((await witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl})).added,0);
 rollback=true;await assert.rejects(witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl}),/absent/);rollback=false;
 await writeFile(join(directory,'1.json'),'changed\n');await assert.rejects(witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl}),/rewritten/);
 await rm(join(directory,'1.json'));rewrite=true;await assert.rejects(witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl}),/digest mismatch/);

 rewrite=false;let gapRequests=0;
 const gapFetch=async url=>{
  if(!url.includes('/ledger?'))return fetchImpl(url);
  if(++gapRequests>1)throw Error('Unexpected repeated ledger request');
  return new Response(JSON.stringify({events:[{sequence:2,event,event_sha256:ledgerLeaf(event)}]}));
 };
 await assert.rejects(witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl:gapFetch}),/continuity or digest mismatch/);
 assert.equal(gapRequests,1,'A missing sequence must stop at the first response.');
 const extraFetch=async url=>url.includes('/ledger?')?new Response(JSON.stringify({events:[1,2].map(sequence=>({sequence,event,event_sha256:ledgerLeaf(event)}))})):fetchImpl(url);
 assert.deepEqual(await witnessCheckpoints({directory,registry:testRegistry,registrySha256:pin,fetchImpl:extraFetch}),{added:1,last_sequence:1},'Later events in a valid page do not belong to this checkpoint.');
}finally{await rm(directory,{recursive:true,force:true});}
console.log('Library trust: registered-key match, API/registry substitution, altered checkpoint, revocation, independent witness, idempotence, rollback, rewrite and missing-sequence rejection, and later-event boundaries passed.');
