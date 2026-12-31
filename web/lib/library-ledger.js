import {sha256BytesHex,sha256TextHex} from './sha256-sync.js';
import {canonicalJson} from './report-utils.js';
const bytes=h=>Uint8Array.from(h.match(/../g)||[],v=>parseInt(v,16));
export const LEDGER_DOMAIN='DEEPBOM public-library checkpoint v1\n';
export function ledgerLeaf(event){return sha256BytesHex(new Uint8Array([0,...new TextEncoder().encode(canonicalJson(event))]));}
export function ledgerRoot(hashes){
 if(!hashes.length)return sha256BytesHex(new Uint8Array());
 if(hashes.some(h=>!(/^[a-f0-9]{64}$/).test(h)))throw Error('Invalid ledger leaf digest.');
 function root(list){if(list.length===1)return list[0];let k=1;while(k*2<list.length)k*=2;return sha256BytesHex(new Uint8Array([1,...bytes(root(list.slice(0,k))),...bytes(root(list.slice(k)))]));}return root(hashes);
}
export async function verifyLibraryCheckpoint(checkpoint,jwk){
 try{const {signature,...body}=checkpoint;if(body.schema!=='deepbom.library_checkpoint.v1'||signature?.algorithm!=='ES256'||body.key_sha256!==sha256TextHex(canonicalJson(jwk)))return false;
 const key=await crypto.subtle.importKey('jwk',jwk,{name:'ECDSA',namedCurve:'P-256'},false,['verify']);
 const raw=Uint8Array.from(atob(signature.value),c=>c.charCodeAt(0));
 return await crypto.subtle.verify({name:'ECDSA',hash:'SHA-256'},key,raw,new TextEncoder().encode(LEDGER_DOMAIN+canonicalJson(body)));}catch{return false;}
}

export async function verifyTrustedLibraryCheckpoint(checkpoint,jwk,registry,{registrySha256}={}){
 const {validateSigningKeyRegistry,publicJwkThumbprint}=await import('./signing-key-trust.js');
 if(!validateSigningKeyRegistry(registry).valid||!registrySha256||sha256TextHex(canonicalJson(registry))!==registrySha256)return {verified:false,reason:'Public key registry does not match the version-controlled trust anchor.'};
 const thumbprint=publicJwkThumbprint(jwk),key=registry.keys.find(k=>k.signer_class==='LIBRARY_CHECKPOINT_KEY'&&k.rfc7638_thumbprint_sha256===thumbprint);
 if(!key||!key.allowed_scopes.includes('library_checkpoint'))return {verified:false,reason:'API key does not match a registered library checkpoint key.'};
 if(key.status==='revoked')return {verified:false,reason:'Library checkpoint key is revoked.'};
 if(!checkpoint)return {verified:null,reason:'Registered library key matched. No checkpoint yet.'};
 const at=Date.parse(checkpoint.created_at);
 if(!Number.isFinite(at)||at<Date.parse(key.valid_from)||(key.valid_until&&at>Date.parse(key.valid_until)))return {verified:false,reason:'Checkpoint is outside the registered key validity interval.'};
 const verified=await verifyLibraryCheckpoint(checkpoint,jwk);
 return {verified,reason:verified?'Checkpoint signature verified against the registered library key. Displayed event digests checked separately; retain the external checkpoint witness.':'Checkpoint signature mismatch.'};
}
