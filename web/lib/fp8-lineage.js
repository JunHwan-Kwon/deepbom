import {readBytes} from './numerical-ir/weight-sources.js';
import {isArtifactPayloadSource} from './artifact-bundle.js';
import {Sha256Accumulator} from './sha256-sync.js';

export const FP8_METHODS=Object.freeze(['fp8_e4m3fn_channel_fp32_divide','fp8_e4m3fn_channel_bf16_divide','fp8_e4m3fn_channel_fp32_reciprocal','fp8_e4m3fn_channel_bf16_reciprocal','fp8_e4m3fn_block128_reciprocal']);
export const fp8Method=method=>FP8_METHODS.includes(method);
const f32=Math.fround,view=new DataView(new ArrayBuffer(4));
export function roundBf16(x){view.setFloat32(0,x,true);let u=view.getUint32(0,true);if((u&0x7f800000)!==0x7f800000)u=(u+0x7fff+((u>>>16)&1))>>>0;view.setUint32(0,u&0xffff0000,true);return view.getFloat32(0,true);}
const levels=Array.from({length:127},(_,i)=>{const e=i>>>3,m=i&7;return e===0?m/512:(1+m/8)*2**(e-7);});
export function encodeE4M3fn(x){
 if(!Number.isFinite(x))throw Error('FP8 profile requires finite operands.');
 const sign=x<0||Object.is(x,-0)?128:0,a=Math.min(Math.abs(x),448);
 let lo=0,hi=126;while(lo<hi){const mid=(lo+hi)>>>1;if(levels[mid]<a)lo=mid+1;else hi=mid;}
 if(lo&&a-levels[lo-1]<levels[lo]-a)lo--;else if(lo&&a-levels[lo-1]===levels[lo]-a&&(lo&1))lo--;
 return lo|sign;
}
export function fp8ScaleName(name,method){return name+(method==='fp8_e4m3fn_block128_reciprocal'?'_scale_inv':'_scale');}
export function fp8Profile(method){return {encoding:'E4M3FN',rounding:'nearest_even',finite_saturation:448,
 scale:method==='fp8_e4m3fn_block128_reciprocal'?'128x128 block maximum; fl32(maximum * fl32(1/448)), minimum fl32(1e-12); serialized BF16 scale verified':'serialized positive BF16 per-output-channel scale; scale-selection recipe not inferred',
 code:method.endsWith('block128_reciprocal')?'fl32(x / computed scale)':method.endsWith('channel_bf16_reciprocal')?'bf16(fl32(x * bf16(fl32(1/scale))))':method.endsWith('channel_fp32_reciprocal')?'fl32(x * fl32(1/scale))':method.endsWith('channel_bf16_divide')?'bf16(fl32(x / scale))':'fl32(x / scale)',
 source:'https://onnx.ai/onnx/technical/float8.html',boundary:'Stored code conformance under the selected procedure. Serialized scale binding alone does not establish calibration or observer quality.'};}
export function payloadReader(source,analysis,tensor){
 const input=isArtifactPayloadSource(source)?source.member(tensor.shard_path):source;
 const start=analysis.format==='gguf'?analysis.gguf.tensor_data_offset+tensor.data_offset:8+(tensor.shard_header_byte_length??analysis.safetensors.header_byte_length)+tensor.data_offset;
 return (offset,length)=>{if(!Number.isSafeInteger(offset)||!Number.isSafeInteger(length)||offset<0||length<0||offset+length>tensor.byte_length)throw Error('Tensor payload range is invalid.');return readBytes(input,start+offset,start+offset+length);};
}
export async function compareFp8({base,source,scale,candidateSource,candidateAnalysis,method,signal,onProgress}){
 const fail=reason=>({status:'not_assessed',reason});
 if(base.dtype!=='BFLOAT16'||source.dtype!=='F8_E4M3'||base.shape.length!==2||!base.readWindow)return fail('fp8_profile_requires_bf16_matrix_and_e4m3fn_codes');
 const [height,width]=base.shape,block=method.endsWith('block128_reciprocal'),scaleShape=block?[Math.ceil(height/128),Math.ceil(width/128)]:[height,1];
 if(!scale||scale.dtype!=='BFLOAT16'||JSON.stringify(scale.shape)!==JSON.stringify(scaleShape)||!scale.readWindow)return fail('fp8_scale_shape_or_dtype_not_supported');
 const tensors=candidateAnalysis.tensors,codeTensor=tensors.find(t=>t.name===source.name),scaleTensor=tensors.find(t=>t.name===scale.name);
 if(!codeTensor||!scaleTensor||codeTensor.byte_length!==height*width)return fail('fp8_payload_contract_invalid');
 const read=payloadReader(candidateSource,candidateAnalysis,codeTensor),scaleRead=payloadReader(candidateSource,candidateAnalysis,scaleTensor);
 const sd=new Sha256Accumulator(),actualDigest=new Sha256Accumulator(),predictedDigest=new Sha256Accumulator();
 for(let at=0;at<scaleTensor.byte_length;at+=1048576){signal?.throwIfAborted();sd.update(await scaleRead(at,Math.min(1048576,scaleTensor.byte_length-at)));}
 let mismatches=0,scaleMismatches=0,clipped=0,nonfinite=0;
 const witnesses=[];
 // Whole row groups keep per-channel and block scales independent of IO chunks.
 const rowsPerChunk=block?128:Math.max(1,Math.floor(1048576/width));
 if(width*rowsPerChunk>32*1024*1024)return fail('fp8_row_group_exceeds_memory_budget');
 for(let y=0;y<height;y+=rowsPerChunk){
  signal?.throwIfAborted();const h=Math.min(rowsPerChunk,height-y),n=h*width;
  const a=await base.readWindow(y*width,n),s=await scale.readWindow(block?y/128*scaleShape[1]:y,block?scaleShape[1]:h);
  if(a.reason||s.reason)return fail(a.reason||s.reason);
  if(s.values.some(x=>!Number.isFinite(x)||x<=0))return fail('fp8_scale_not_finite_positive');
  const codes=await read(y*width,n),predicted=new Uint8Array(n),computed=block?new Float32Array(scaleShape[1]):s.values;
  if(block){
   for(let i=0;i<n;i++){if(!Number.isFinite(a.values[i]))return fail('nonfinite_reference');const j=Math.floor((i%width)/128);computed[j]=Math.max(computed[j],Math.abs(a.values[i]));}
   for(let j=0;j<computed.length;j++){computed[j]=Math.max(f32(computed[j]*f32(1/448)),f32(1e-12));if(!Object.is(roundBf16(computed[j]),s.values[j]))scaleMismatches++;}
  }
  for(let i=0;i<n;i++){
   const x=a.values[i],scaleValue=computed[block?Math.floor((i%width)/128):Math.floor(i/width)];
   if(!Number.isFinite(x)||(codes[i]&127)===127){nonfinite++;continue;}
   let q;if(method.endsWith('channel_bf16_reciprocal'))q=roundBf16(f32(x*roundBf16(f32(1/scaleValue))));else if(method.endsWith('channel_fp32_reciprocal'))q=f32(x*f32(1/scaleValue));else{q=f32(x/scaleValue);if(method.endsWith('channel_bf16_divide'))q=roundBf16(q);}
   if(!Number.isFinite(q))return fail('fp8_internal_nonfinite');
   if(Math.abs(q)>448)clipped++;
   predicted[i]=encodeE4M3fn(q);
   if(predicted[i]!==codes[i]){mismatches++;if(witnesses.length<8)witnesses.push({index:y*width+i,reference:x,scale:scaleValue,expected:predicted[i],stored:codes[i]});}
  }
  actualDigest.update(codes);predictedDigest.update(predicted);onProgress?.({phase:'values',tensor:source.name,completed:Math.min(height,y+h)*width,total:height*width});
 }
 if(nonfinite)return fail('nonfinite_fp8_encoding_or_reference');
 return {status:mismatches||scaleMismatches?'out_of_bound':'match',reason:null,compared_value_count:String(height*width),rounding_mismatch_count:String(mismatches),scale_mismatch_count:String(scaleMismatches),nonfinite_count:'0',saturated_reference_count:String(clipped),
  fp8_contract:{...fp8Profile(method),method,scale:{name:scale.name,dtype:'BF16',shape:scale.shape,payload_sha256:sd.digestHex(),derivation_checked:block,derivation_mismatches:String(scaleMismatches)},candidate_payload_sha256:actualDigest.digestHex(),predicted_payload_sha256:predictedDigest.digestHex(),witnesses},
  arithmetic:'Explicit E4M3FN code and bound-scale comparison; no historical producer inference',numerical_similarity:null};
}
