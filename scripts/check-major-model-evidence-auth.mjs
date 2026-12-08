import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {smallFile,sourceFile,wholeFile} from './major-model-evidence-lib.mjs';
import {approvedHubFetch,readApprovedHubToken} from './major-model-evidence-auth.mjs';
const calls=[],token='test-credential-not-real';
const request=approvedHubFetch(async(url,options)=>{
 calls.push({url:String(url),headers:new Headers(options.headers)});
 if(calls.length===1)return new Response(null,{status:302,headers:{Location:'https://cdn.example.test/signed-file'}});
 return new Response('ok');
},token);
assert.equal(await(await request('https://huggingface.co/owner/repo/resolve/commit/model.safetensors',{headers:{Range:'bytes=0-7'}})).text(),'ok');
assert.equal(calls[0].headers.get('Authorization'),`Bearer ${token}`);
assert.equal(calls[1].headers.get('Authorization'),null);
assert.equal(calls[1].headers.get('Range'),'bytes=0-7');
assert(calls.every(call=>!call.url.includes(token)));
let external;
await approvedHubFetch(async(url,options)=>{external=options;return new Response('ok');},token)('https://other.example.test/file',{});
assert.equal(new Headers(external.headers).get('Authorization'),null);
await assert.rejects(approvedHubFetch(async()=>new Response(null,{status:302,headers:{Location:'http://huggingface.co/file'}}),token)('https://huggingface.co/file'),/Untrusted/);
await assert.rejects(readApprovedHubToken({HF_TOKEN:'bad\ncredential'}),/Invalid HF/);
await assert.rejects(readApprovedHubToken({HF_TOKEN_PATH:'/tmp/deepbom-nonexistent-approved-token-file'}),/authentication is absent/);
assert.equal(await readApprovedHubToken({HF_TOKEN:token}),token);
const cache=await mkdtemp(path.join(tmpdir(),'deepbom-gated-auth-'));
const originalFetch=globalThis.fetch;
try{
 const model={repository:'test/model',revision:'a'.repeat(40)};
 const descriptor={path:'model.safetensors',size_bytes:8,upstream_sha256:'b'.repeat(64)};
 for(const status of [401,403]){
  for(const inspect of [
   ()=>smallFile(model,{...descriptor,path:'config.json'},cache),
   ()=>sourceFile(model,descriptor,cache).slice(0,8).arrayBuffer(),
   ()=>wholeFile(model,descriptor,cache),
  ]){
   let attempts=0,cancelled=false;
   globalThis.fetch=async()=>{
    attempts++;
    return new Response(new ReadableStream({cancel(){cancelled=true;}}),{status});
   };
   await assert.rejects(inspect,error=>error.code==='HF_ACCESS_RESTRICTED'&&error.message===`Hugging Face access restricted: HTTP ${status}`);
   assert.equal(attempts,1,'Access restrictions must not be retried');
   assert.equal(cancelled,true,'Rejected response must be released');
  }
 }
}finally{globalThis.fetch=originalFetch;await rm(cache,{recursive:true,force:true});}
console.log('Approved Hub auth: credential boundaries and metadata/range/full-download access restrictions passed; 401/403 remain explicit and are not retried.');
