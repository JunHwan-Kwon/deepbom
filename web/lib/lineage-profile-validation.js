import {GGML_TYPE_TRAITS} from './gguf-storage-types.js';
import {canonicalJson} from './report-utils.js';
import {lineageProfile,producerMethod} from './lineage-profiles.js';
import {fp8Method} from './fp8-lineage.js';
import {ggufMethod} from './gguf-lineage.js';
const decimal=x=>typeof x==='string'&&/^(0|[1-9][0-9]*)$/.test(x),hash=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const require=(x,message)=>{if(!x)throw Error(message);};
export function validateProfileObservation(receipt,row){
 const method=receipt.hypothesis.method;if(!row.compared_value_count)return;
 if(producerMethod(method)&&row.quantization){
  require(canonicalJson(row.producer_profile)===canonicalJson(lineageProfile(method)),'Missing or changed producer profile.');
  const d=row.numerical_domain,keys=['assessed_value_count','precast_out_of_range','positive_exceedances','negative_exceedances','saturation_contradictions'];
  if(['INT8','INT32'].includes(row.candidate_dtype)){
   require(d&&d.dtype===row.candidate_dtype&&keys.every(k=>decimal(d[k])),'Missing producer numerical domain.');
   require(d.assessed_value_count===row.compared_value_count&&d.precast_out_of_range===row.saturated_reference_count&&BigInt(d.positive_exceedances)+BigInt(d.negative_exceedances)===BigInt(d.precast_out_of_range)&&BigInt(d.saturation_contradictions)<=BigInt(d.precast_out_of_range),'Producer numerical domain counts disagree.');
   require(Array.isArray(d.witnesses)&&d.witnesses.length<=16&&d.witnesses.every(w=>Number.isSafeInteger(w.index)&&w.index>=0&&BigInt(w.index)<BigInt(row.compared_value_count)),'Invalid numerical-domain witness.');
  }
 }
 if(fp8Method(method)&&row.candidate_dtype==='F8_E4M3'){
  const c=row.fp8_contract,s=c?.scale;require(c?.encoding==='E4M3FN'&&c.method===method&&s?.dtype==='BF16'&&typeof s.name==='string'&&s.name&&hash(s.payload_sha256),'Missing FP8 encoding or scale identity.');
  require(Array.isArray(s.shape)&&s.shape.length===2&&s.shape.every(x=>Number.isSafeInteger(x)&&x>0)&&decimal(s.derivation_mismatches)&&row.scale_mismatch_count===s.derivation_mismatches,'Invalid FP8 scale comparison.');
  const block=method==='fp8_e4m3fn_block128_reciprocal',expected=block?[Math.ceil(row.shape[0]/128),Math.ceil(row.shape[1]/128)]:[row.shape[0],1];
  require(row.shape.length===2&&canonicalJson(s.shape)===canonicalJson(expected)&&s.name===row.candidate+(block?'_scale_inv':'_scale')&&s.derivation_checked===block&&BigInt(s.derivation_mismatches)<=BigInt(expected[0]*expected[1])&&(block||s.derivation_mismatches==='0'),'FP8 scale scope is inconsistent.');
  require(hash(c.candidate_payload_sha256)&&hash(c.predicted_payload_sha256)&&((c.candidate_payload_sha256===c.predicted_payload_sha256)===(row.rounding_mismatch_count==='0')),'FP8 payload digests disagree with comparison.');
  require(decimal(row.saturated_reference_count),'Missing FP8 clipping observations.');
 }
 if(ggufMethod(method)&&!['FLOAT16','FLOAT32','BFLOAT16'].includes(row.candidate_dtype)){
  const c=row.gguf_contract,p=lineageProfile(method);require(c&&c.type===row.candidate_dtype&&c.kernel_sha256===p.kernel_sha256&&c.encoder===p.encoder&&c.arithmetic===p.arithmetic,'Missing GGUF encoder identity.');
  const trait=Object.values(GGML_TYPE_TRAITS).find(t=>t.name===row.candidate_dtype);require(trait&&c.block_elements===trait.block_elements&&c.block_bytes===trait.block_bytes,'GGUF type and block layout disagree.');
  require(['compared_bytes','different_bytes','different_blocks'].every(k=>decimal(c[k]))&&Number.isSafeInteger(c.block_elements)&&c.block_elements>0&&Number.isSafeInteger(c.block_bytes)&&c.block_bytes>0,'Invalid GGUF payload counts.');
  require(BigInt(c.compared_bytes)*BigInt(c.block_elements)===BigInt(row.compared_value_count)*BigInt(c.block_bytes)&&BigInt(c.different_bytes)<=BigInt(c.compared_bytes)&&(c.different_bytes==='0')===(c.different_blocks==='0')&&BigInt(c.different_bytes)>=BigInt(c.different_blocks)&&BigInt(c.different_bytes)<=BigInt(c.different_blocks)*BigInt(c.block_bytes)&&BigInt(c.different_blocks)*BigInt(c.block_elements)===BigInt(row.different_value_count),'GGUF payload coverage is inconsistent.');
  require(hash(c.candidate_payload_sha256)&&hash(c.predicted_payload_sha256)&&((c.candidate_payload_sha256===c.predicted_payload_sha256)===(c.different_bytes==='0')),'GGUF payload digests disagree with comparison.');
  if(c.importance)require(canonicalJson(receipt.hypothesis.importance)===canonicalJson(Object.fromEntries(['sha256','byte_length','entries','normalization'].map(k=>[k,c.importance[k]])))&&hash(c.importance.sha256),'GGUF importance identity mismatch.');
 }
 if(row.preserved_payload){const p=row.preserved_payload;require(hash(p.baseline_sha256)&&hash(p.candidate_sha256)&&((p.baseline_sha256===p.candidate_sha256)===(row.different_value_count==='0')),'Preserved payload digests disagree with comparison.');}
}
