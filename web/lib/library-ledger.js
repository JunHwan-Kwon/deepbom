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
