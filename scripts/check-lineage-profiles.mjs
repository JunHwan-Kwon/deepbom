import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {encodeE4M3fn,roundBf16} from '../web/lib/fp8-lineage.js';
import {readMetadataModelFile} from '../web/lib/metadata-model-adapters.js';
import {verifyWeightLineage,validateWeightLineage} from '../web/lib/weight-lineage.js';
import {assessLineagePolicy,validateLineagePolicyResult} from '../web/lib/lineage-policy.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
await initializeNumericalWasm();
const levels=Array.from({length:127},(_,i)=>i<8?i*2**-9:((i&7)+8)*2**((i>>>3)-10));
for(let i=0;i<127;i++){assert.equal(encodeE4M3fn(levels[i]),i);assert.equal(encodeE4M3fn(-levels[i]),i|128);if(i<126)assert.equal(encodeE4M3fn((levels[i]+levels[i+1])/2),i%2?i+1:i);}
assert.equal(encodeE4M3fn(1000),126);assert.throws(()=>encodeE4M3fn(Infinity));assert.equal(roundBf16(1+2**-8),1);assert.equal(roundBf16(1+3*2**-8),1+2**-6);
function bf16(values){const bytes=new Uint8Array(values.length*2),v=new DataView(bytes.buffer),x=new DataView(new ArrayBuffer(4));values.forEach((n,i)=>{x.setFloat32(0,roundBf16(n),true);v.setUint16(2*i,x.getUint32(0,true)>>>16,true);});return bytes;}
function safe(tensors){let offset=0;const header={},payload=[];for(const [name,dtype,shape,bytes]of tensors){header[name]={dtype,shape,data_offsets:[offset,offset+bytes.length]};offset+=bytes.length;payload.push(bytes);}let text=JSON.stringify(header);text+=' '.repeat((8-text.length%8)%8);const h=new TextEncoder().encode(text),prefix=new Uint8Array(8);new DataView(prefix.buffer).setBigUint64(0,BigInt(h.length),true);const blob=new Blob([prefix,h,...payload]);blob.name='model.safetensors';return blob;}
async function compare(a,b,method){const [x,y]=await Promise.all([a,b].map(f=>readMetadataModelFile(f,'safetensors',{scanMode:'structure'})));return validateWeightLineage(await verifyWeightLineage({baselineSource:a,candidateSource:b,baselineAnalysis:x.analysis,candidateAnalysis:y.analysis,method}));}
const x=[0,-0,1,-1,1.5,0.5,448,-448],a=safe([['layer.weight','BF16',[2,4],bf16(x)]]),b=safe([['layer.weight','F8_E4M3',[2,4],new Uint8Array(x.map(encodeE4M3fn))],['layer.weight_scale','BF16',[2,1],bf16([1,1])]]);
const method='fp8_e4m3fn_channel_bf16_reciprocal',good=await compare(a,b,method);assert.equal(good.coverage.matched,1);assert.equal(good.coverage.compared_values,'8');assert.deepEqual(good.coverage.excluded_quantization_parameters.candidate,['layer.weight_scale']);
const policy=assessLineagePolicy(good,'no_clipping');assert.equal(policy.decision,'ACCEPT');validateLineagePolicyResult(good,policy);
const altered=new Uint8Array(x.map(encodeE4M3fn));altered[3]^=1;const bad=await compare(a,safe([['layer.weight','F8_E4M3',[2,4],altered],['layer.weight_scale','BF16',[2,1],bf16([1,1])]]),method);assert.equal(bad.coverage.out_of_bound,1);assert.equal(assessLineagePolicy(bad,'full_reference').decision,'REJECT');
const absent=await compare(a,safe([['layer.weight','F8_E4M3',[2,4],new Uint8Array(x.map(encodeE4M3fn))]]),method);assert.equal(absent.coverage.not_assessed,1);assert.equal(assessLineagePolicy(absent,'candidate_parameters').decision,'HOLD');
for(const mutate of [r=>delete r.hypothesis.profile,r=>delete r.tensors[0].fp8_contract,r=>delete r.tensors[0].baseline,r=>r.tensors[0].fp8_contract.scale.shape=[1,2],r=>r.tensors[0].fp8_contract.scale.derivation_checked=true,r=>r.tensors[0].fp8_contract.scale.payload_sha256='bad',r=>r.tensors[0].fp8_contract.predicted_payload_sha256='f'.repeat(64)]){const r=structuredClone(good);mutate(r);const{receipt_sha256,...body}=r;r.receipt_sha256=sha256TextHex(canonicalJson(body));assert.throws(()=>validateWeightLineage(r));}
const forged=structuredClone(policy);forged.decision='REJECT';assert.throws(()=>validateLineagePolicyResult(good,forged));
const module=await WebAssembly.compile(readFileSync('pkg/gguf_lineage.wasm'));assert.deepEqual(WebAssembly.Module.imports(module).map(x=>x.name).sort(),['fd_close','fd_fdstat_get','fd_seek','fd_write']);
console.log('Conversion profiles passed: all E4M3FN finite codes and midpoints, BF16 ties, full-value comparison, missing scales, mutation, policy precedence, receipt semantic controls and sandboxed encoder imports.');
