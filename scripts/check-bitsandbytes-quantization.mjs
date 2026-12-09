import assert from 'node:assert/strict';
import { readMetadataModelFile } from '../web/lib/metadata-model-adapters.js';
import { buildSafeTensorsQuantizationContract } from '../web/lib/safetensors-quantization-contract.js';
import { safeTensorsQuantizationPropertyEntries } from '../web/lib/safetensors-quantization-export.js';
import fs from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { buildMlBomDocument } from '../web/lib/report-mlbom.js';
import { buildEngineeringBundleArtifactFiles } from '../web/lib/report-evidence.js';
const nf4=[-1,-0.6961928009986877,-0.5250730514526367,-0.39491748809814453,-0.28444138169288635,-0.18477343022823334,-0.09105003625154495,0,0.07958029955625534,0.16093020141124725,0.24611230194568634,0.33791524171829224,0.44070982933044434,0.5626170039176941,0.7229568362236023,1];
const fp4=[0,0.0625,8,12,4,6,2,3,0,-0.0625,-8,-12,-4,-6,-2,-3].map(x=>x/12);
const floats=values=>{const b=Buffer.alloc(values.length*4);values.forEach((x,i)=>b.writeFloatLE(x,4*i));return b;};
function fixture({kind='nf4',nested=false,logical=65,storage='U8',mutate=()=>{},metadataText}={}){
 const data={},add=(suffix,dtype,shape,payload)=>data['layer.weight'+suffix]={dtype,shape,payload};
 const size=Math.ceil(logical/2),width={U8:1,F16:2,BF16:2,F32:4}[storage];
 add('',storage,[size/width,1],Buffer.alloc(size,0x17));
 add('.absmax',nested?'U8':'F32',[Math.ceil(logical/32)],nested?Buffer.alloc(Math.ceil(logical/32),128):floats(Array(Math.ceil(logical/32)).fill(1)));
 add('.quant_map','F32',[16],floats(kind==='nf4'?nf4:fp4));
 const meta={quant_type:kind,blocksize:32,dtype:'float16',shape:[1,logical]};
 if(nested){Object.assign(meta,{nested_blocksize:256,nested_dtype:'float32',nested_offset:1});add('.nested_absmax','F32',[1],floats([1]));add('.nested_quant_map','F32',[256],floats(Array.from({length:256},(_,i)=>(i-128)/128)));}
 const payload=Buffer.from(metadataText??JSON.stringify(meta));add('.quant_state.bitsandbytes__'+kind,'U8',[payload.length],payload);
 mutate(data);
 let offset=0;const header={};for(const [name,row]of Object.entries(data)){header[name]={dtype:row.dtype,shape:row.shape,data_offsets:[offset,offset+row.payload.length]};offset+=row.payload.length;}
 const json=Buffer.from(JSON.stringify(header));const length=Buffer.alloc(8);length.writeBigUInt64LE(BigInt(json.length));return Buffer.concat([length,json,...Object.values(data).map(t=>t.payload)]);
}
async function analyze(raw,scanMode='full'){
 const {analysis}=await readMetadataModelFile(new File([raw],'fixture.safetensors'),'safetensors',{scanMode});analysis.model_sha256=createHash('sha256').update(raw).digest('hex');return analysis;
}
let count=0;
for(const kind of ['nf4','fp4'])for(const nested of [false,true])for(const storage of ['U8','F16','BF16','F32']){
 const a=await analyze(fixture({kind,nested,storage,logical:64})),c=a.safetensors.quantization_contract;
 assert.equal(c.status,'assessed',JSON.stringify(c.modules));assert.equal(c.logical_weight_element_count,'64');assert.equal(c.packed_weight_storage_bits,'256');assert.equal(c.packing_padding_bits,'0');
 assert.equal(c.modules[0].nested_quantization,nested);assert.equal(c.modules[0].metadata.quant_type,kind);
 assert(safeTensorsQuantizationPropertyEntries(a).some(([k,v])=>k.endsWith('QuantizationMethod')&&v==='bitsandbytes'));count++;
}
const odd=await analyze(fixture());assert.equal(odd.safetensors.quantization_contract.packing_padding_bits,'4');
const budgeted=await analyze(fixture({metadataText:' '.repeat(16384)+'{}'}));assert.equal(budgeted.safetensors.quantization_contract.status,'not_assessed');
const shallow=await analyze(fixture(),'structure');assert.equal(shallow.safetensors.quantization_contract.status,'not_assessed');
for(const options of [
 {metadataText:'{"quant_type":"nf4","quant_type":"fp4"}'},
 {metadataText:JSON.stringify({quant_type:'fp4',blocksize:32,dtype:'float16',shape:[1,65]})},
 {metadataText:JSON.stringify({quant_type:'nf4',blocksize:24,dtype:'float16',shape:[1,65]})},
 {mutate:d=>{d['layer.weight.absmax']={dtype:'F32',shape:[1],payload:floats([1])};}},
 {mutate:d=>{d['layer.weight.quant_map'].payload=floats(Array(16).fill(0));}},
 {mutate:d=>{d['layer.weight.absmax'].payload=floats([1,-1,1]);}},
 {nested:true,mutate:d=>{delete d['layer.weight.nested_quant_map'];}},
 {mutate:d=>{d['layer.weight'].payload=Buffer.alloc(32);d['layer.weight'].shape=[32,1];}},
 ]) {const a=await analyze(fixture(options));assert.equal(a.safetensors.quantization_contract.status,'fail',JSON.stringify(options));count++;}
const bundle=buildEngineeringBundleArtifactFiles(odd,{reportContext:{identity:{filename:'fixture.safetensors',format:'safetensors'}},rawEvidenceContext:{identity:{filename:'fixture.safetensors',format:'safetensors'}},mlBomDocument:buildMlBomDocument(odd,{hash:''})});
assert(bundle.some(f=>f.name==='engineering_evidence.json'));
const declared=buildSafeTensorsQuantizationContract({quantization_config:{quant_method:'bitsandbytes',load_in_8bit:true}},odd.tensors);
assert.equal(declared.status,'fail');
const eightBit=buildSafeTensorsQuantizationContract({quantization_config:{quant_method:'bitsandbytes',load_in_8bit:true}},[]);
assert.equal(eightBit.status,'not_assessed');assert.equal(eightBit.bits,null);
const mixed=buildSafeTensorsQuantizationContract({quantization_config:{quant_method:'gptq'}},odd.tensors);assert.equal(mixed.status,'fail');
// Optional independently generated upstream QuantState + safetensors files.
for(const file of process.argv.slice(2)){
 const a=await analyze(await fs.readFile(file));assert.equal(a.safetensors.quantization_contract.status,'assessed',JSON.stringify(a.safetensors.quantization_contract));count++;
}
console.log(`bitsandbytes: ${count+4} real SafeTensors parses/scans plus config conflicts; NF4/FP4, nested storage, U8/F16/BF16/F32 packing, odd padding, invalid JSON/codebooks/scales and exports passed.`);

for(const mutate of [
 c=>c.semantic_status='fail',
 c=>c.modules[0].logical_weight_element_count='999',
 c=>c.observed_quantization.candidate_tensors[0].dtype='F64',
 c=>c.observed_quantization.declaration_count=99,
]){
 const altered=structuredClone(odd);mutate(altered.safetensors.quantization_contract);
 assert.throws(()=>buildEngineeringBundleArtifactFiles(altered,{reportContext:{identity:{filename:'fixture.safetensors',format:'safetensors'}},rawEvidenceContext:{identity:{filename:'fixture.safetensors',format:'safetensors'}},mlBomDocument:buildMlBomDocument(altered,{hash:''})}),/CF-SAFETENSORS-QUANT-001/);
}
const configured=structuredClone(odd),config={quantization_config:{quant_method:'bitsandbytes',load_in_4bit:true},text_config:{quantization_config:{declared_extra:'retained'}}};
const {buildHfSafeTensorsContract}=await import("../web/lib/hf-safetensors-contract.js");
configured.safetensors.hf_architecture_contract=buildHfSafeTensorsContract(config,configured.tensors);
configured.safetensors.quantization_contract=buildSafeTensorsQuantizationContract(config,configured.tensors);
assert(buildEngineeringBundleArtifactFiles(configured,{reportContext:{identity:{filename:'fixture.safetensors',format:'safetensors'}},rawEvidenceContext:{identity:{filename:'fixture.safetensors',format:'safetensors'}},mlBomDocument:buildMlBomDocument(configured,{hash:''})}).length);
console.log('bitsandbytes report reconstruction includes semantic status, complete observations and nested declarations; four tampered contracts rejected.');
