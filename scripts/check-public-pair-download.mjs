import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {publicArtifactSource,acquirePublicArtifact,mountPublicPairDownload} from '../web/lib/public-pair-download.js';
const bytes=new Uint8Array([1,2,3,4]),sha256=createHash('sha256').update(bytes).digest('hex');
const descriptor={access:'anonymous_public',repository:'owner/model',revision:'a'.repeat(40),path:'onnx/model.onnx',size_bytes:4,artifact_sha256:sha256};
const model=d=>({evidence:{source_descriptor:d}}),source=publicArtifactSource(model(descriptor));
assert.equal(source.url,'https://huggingface.co/owner/model/resolve/'+descriptor.revision+'/onnx/model.onnx');
assert.equal(publicArtifactSource(model({...descriptor,source_download:'samples/mnist.onnx',path:undefined})).name,'mnist.onnx');
assert.equal(publicArtifactSource(model({...descriptor,path:'model Q4.gguf'})).name,'model Q4.gguf');
assert.equal(publicArtifactSource(model({...descriptor,revision:'main'})),null);
assert.equal(publicArtifactSource(model({...descriptor,access:'private'})),null);
assert.equal(publicArtifactSource(model({...descriptor,path:'../model.onnx'})),null);
let options;
const file=await acquirePublicArtifact(source,{fetchImpl:async(url,opts)=>{options=opts;assert.equal(url,source.url);return new Response(bytes);}});
assert.equal(file.name,'model.onnx');assert.deepEqual(new Uint8Array(await file.arrayBuffer()),bytes);assert.equal(options.credentials,'omit');
await assert.rejects(acquirePublicArtifact(source,{fetchImpl:async()=>new Response(new Uint8Array([1,2,3,5]))}),/identity/);
await assert.rejects(acquirePublicArtifact(source,{fetchImpl:async()=>new Response(bytes.slice(0,3))}),/identity/);
await assert.rejects(acquirePublicArtifact(source,{fetchImpl:async()=>new Response(new Uint8Array(5))}),/limit|large|exceed/i);
await assert.rejects(acquirePublicArtifact({...source,bytes:513*1048576},{fetchImpl:async()=>assert.fail('No oversized download')}),/limit/);
const controller=new AbortController();controller.abort();await assert.rejects(acquirePublicArtifact(source,{signal:controller.signal,fetchImpl:async()=>new Response(bytes)}),/abort/i);
// A disposed comparison must not overwrite the replacement view's status.
const originalDocument=globalThis.document,originalFetch=globalThis.fetch,children=[],statuses=[];
try{
 globalThis.document={createTextNode:text=>({textContent:text}),createElement:()=>({children:[],append(...nodes){this.children.push(...nodes)},setAttribute(){},textContent:'',style:{}})};
 globalThis.fetch=async(_url,{signal})=>new Promise((_,reject)=>signal.addEventListener('abort',()=>reject(signal.reason),{once:true}));
 for(const size of [60,300]){
  const nodes=[],stop=mountPublicPairDownload({append(...n){nodes.push(...n)}},[model({...descriptor,size_bytes:size*1048576}),model({...descriptor,size_bytes:size*1048576})],()=>assert.fail('Oversized pair'));
  const check=nodes[1].children[0],button=nodes[2];assert(button.disabled);
  check.checked=true;check.onchange();assert.equal(button.disabled,size===300);
  check.checked=false;check.onchange();assert(button.disabled);stop();
 }
 const dispose=mountPublicPairDownload({append(...nodes){children.push(...nodes);}},[model(descriptor),model(descriptor)],()=>assert.fail('Cancelled files must not be selected'),value=>statuses.push(value));
 const pending=children[2].onclick();assert.equal(statuses.length,1);dispose();await pending;
 assert.equal(statuses.length,1,'No stale cancellation status');
}finally{globalThis.document=originalDocument;globalThis.fetch=originalFetch;}
console.log('Public download regressions passed.');
