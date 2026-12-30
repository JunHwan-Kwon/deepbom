import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash,webcrypto} from 'node:crypto';
import {ledgerRoot,ledgerLeaf,verifyLibraryCheckpoint} from '../web/lib/library-ledger.js';
import {readHuggingFaceInventory} from '../web/lib/huggingface-inventory.js';
import {parseHuggingFaceInput} from '../web/lib/huggingface-input.js';
import {libraryEvidence,validateLibrarySubmission} from '../web/lib/library-contract.js';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {linkReceipts} from '../web/lib/receipt-chain.js';
import {lineageStandardBom} from '../web/lib/lineage-standard-export.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
await initializeNumericalWasm();
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const receipt=(await read('web/guides/compare-model-artifacts/examples/fine-tuned/evidence.json')).entries[0].receipt;
for(const [format,schema]of [['cyclonedx','cyclonedx-1.7'],['spdx','spdx-2.3'],['spdx-3.0.1','spdx-3.0.1']])for(const relationship of ['descendant','variant']){const bom=lineageStandardBom(linkReceipts([receipt]),{format,relations:[{relationship,source:'authored acceptance fixture',notes:'source bound'}]});validateStandardBom(bom,schema);if(format==='spdx-3.0.1'&&relationship==='variant'){const edge=bom['@graph'].find(r=>r.type==='Relationship');assert.equal(edge.relationshipType,'hasVariant');assert(edge.from.endsWith(receipt.baseline.sha256));}}
assert.throws(()=>lineageStandardBom(linkReceipts([receipt])),/Declare/);
assert.equal(parseHuggingFaceInput('huggingface.co/test/repo').repository,'test/repo');
for(const name of ['tinymqa1m.Q4_0.gguf','nanofable-1m-fp16.safetensors']){
 const bytes=await readFile('web/samples/'+name),catalog={repository:'test/repo',revision:'a'.repeat(40),files:[{path:name,size:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')}]};let total=0;
 const fetchImpl=async(url,options)=>{assert(url.startsWith('https://huggingface.co/test/repo/resolve/'));const [,a,b]=/^bytes=(\d+)-(\d+)$/.exec(options.headers.Range);const data=bytes.subarray(Number(a),Number(b)+1);total+=data.length;return new Response(data,{status:206,headers:{'content-range':`bytes ${a}-${b}/${bytes.length}`}});};
 const inventory=await readHuggingFaceInventory(catalog,name,{fetchImpl});assert(inventory.tensors.length>0);assert(total<bytes.length);assert.equal(inventory.acquisition.full_file_sha256_verified,false);assert.equal(total,inventory.acquisition.bytes_read);
 await assert.rejects(readHuggingFaceInventory(catalog,name,{fetchImpl:async()=>new Response(bytes)}),/exact byte range/);
 await assert.rejects(readHuggingFaceInventory({...catalog,gated:true},name,{fetchImpl}),/ungated/);
}
const demoSource=await read('web/lineage/example/source.json');
assert.equal(createHash('sha256').update(await readFile('web/lineage/example/fine-tuned-int8.onnx')).digest('hex'),demoSource.sha256);
const demoReceipts=await Promise.all(['01-export','02-update','03-quantize'].map(name=>read('web/lineage/example/'+name+'.json')));
const demoChain=linkReceipts(demoReceipts);assert.equal(demoChain.status,'linked_in_supplied_order');assert.equal(demoReceipts.at(-1).candidate.sha256,demoSource.sha256);assert.equal(demoReceipts.at(-1).status,'consistent');
const envelope=await read('reference/cyclonedx/1.7/examples/mobilenet-v2-quant/deepbom_artifact_evidence_envelope.json'),evidence=libraryEvidence(envelope);
const source={repository:'test/repo',revision:'a'.repeat(40),path:'model.tflite',size:evidence.byte_length,sha256:evidence.artifact_sha256};
const submission={schema:'deepbom.library_submission.v1',source,evidence,analyzer:{version:'2.9.9',bundle_sha256:'b'.repeat(64)},channel:'web',contributor:'',consent:true};
validateLibrarySubmission(submission);assert.throws(()=>validateLibrarySubmission({...submission,consent:false}));assert.throws(()=>validateLibrarySubmission({...submission,token:'private'}));
console.log("Library public contracts: declared lineage schemas and directions, bounded Range and consent projection passed.");
