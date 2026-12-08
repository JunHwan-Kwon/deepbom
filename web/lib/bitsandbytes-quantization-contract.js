import { parseStrictJson } from './strict-json.js';

export const BITSANDBYTES_SOURCE = Object.freeze({
  repository: 'bitsandbytes-foundation/bitsandbytes', commit: 'e886fac725cc4740e7b730262634c524ff6f0e2e',
  path: 'bitsandbytes/functional.py', sha256: '58fd60cf59c0b0e6d65b1b3a6d2ed9fed34859c4a333753562df470998e4dea9',
  layout: 'QuantState.as_dict(packed=True), Linear4bit state_dict',
});
export const BITSANDBYTES_AUXILIARY_SOURCES = Object.freeze([
  {path:"bitsandbytes/utils.py",sha256:"1b5a196e0200b74ee6f7eed2a4b051b488ec8a923c902a6d75f4d62b3f7a83d2"},
  {path:'bitsandbytes/nn/modules.py',sha256:'4376802f3f43d8cf29cb4e2028355fcb4eb4a994e2ab2b97a7ba55581388c4f9'},
  {path:'bitsandbytes/backends/default/ops.py',sha256:'e39afd16dca6e6f34a14305ade0ba4acbb49dc2c7a9baf937341d7e33b682819'},
]);
const MARKER = /^(.*)\.quant_state\.bitsandbytes__(nf4|fp4)$/;
const BLOCKS = new Set([32,64,128,256,512,1024,2048,4096]);
const NF4 = [-1,-0.6961928009986877,-0.5250730514526367,-0.39491748809814453,-0.28444138169288635,-0.18477343022823334,-0.09105003625154495,0,0.07958029955625534,0.16093020141124725,0.24611230194568634,0.33791524171829224,0.44070982933044434,0.5626170039176941,0.7229568362236023,1];
const FP4 = [0,0.0625,8,12,4,6,2,3,0,-0.0625,-8,-12,-4,-6,-2,-3].map(x=>Math.fround(x/12));
export const hasBitsandbytesState = tensors => tensors.some(t=>MARKER.test(t.name));
const count = shape => Array.isArray(shape) && shape.every(n=>Number.isSafeInteger(n)&&n>=0) ? shape.reduce((a,n)=>a*BigInt(n),1n) : null;
const complete = t => t?.numerical_integrity?.status === 'assessed_full_payload';
const values = t => complete(t) && t.numerical_integrity.decoded_values_status === 'complete_binary_value_decoding' ? t.numerical_integrity.decoded_values : null;
const finite = t => complete(t) && !['nan_value_count','positive_infinity_value_count','negative_infinity_value_count'].some(k=>Number(t.numerical_integrity[k]||0)!==0);

export function buildBitsandbytesContract(declarations, tensors, schema) {
  const markers = tensors.filter(t=>MARKER.test(t.name)), byName = new Map(tensors.map(t=>[t.name,t]));
  const configIssues=[];
  for(const {value:d} of declarations) {
    if(d.quant_method && d.quant_method!=='bitsandbytes') configIssues.push('serialized_bitsandbytes_conflicts_with_declared_method');
    if(markers.length && (d.load_in_8bit===true || d._load_in_8bit===true || d.load_in_4bit===false || d._load_in_4bit===false)) configIssues.push('serialized_4bit_state_conflicts_with_config');
  }
  const modules=markers.map(marker=>{
    const [,prefix,kind]=marker.name.match(MARKER), issues=[], residuals=[], bound={};
    const take=(suffix)=>{const t=byName.get(prefix+suffix);if(t)bound[suffix||'weight']={tensor_name:t.name,dtype:t.dtype,shape:t.shape,byte_length:t.byte_length,shard_path:t.shard_path||null,payload_sha256:t.numerical_integrity?.payload_sha256||null};return t;};
    const weight=take(''), state=take(`.quant_state.bitsandbytes__${kind}`), absmax=take('.absmax'), code=take('.quant_map');
    let metadata=null,logical=null,padding=null,scaleCount=null;
    if(markers.filter(t=>t.name.match(MARKER)?.[1]===prefix).length!==1)issues.push('ambiguous_quant_state_for_weight');
    const raw=values(state);
    if(state?.dtype!=='U8' || state.shape?.length!==1)issues.push('quant_state_must_be_bounded_U8_vector');
    else if(state.byte_length>16384)residuals.push('quant_state_payload_budget_exceeded');
    else if(!raw)residuals.push('quant_state_payload_not_completely_decoded');
    else try {
      if(raw.some(n=>!Number.isInteger(n)||n<0||n>255))throw Error('invalid byte');
      metadata=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(Uint8Array.from(raw)),'bitsandbytes QuantState');
      if(!metadata||typeof metadata!=='object'||Array.isArray(metadata))throw Error('expected object');
    }catch{issues.push('invalid_quant_state_json');}
    const nested=metadata && ['nested_blocksize','nested_dtype','nested_offset'].some(k=>Object.hasOwn(metadata,k));
    if(metadata){
      const allowed=new Set(['quant_type','blocksize','dtype','shape','nested_blocksize','nested_dtype','nested_offset']);
      if(Object.keys(metadata).some(k=>!allowed.has(k)))issues.push('unknown_quant_state_field');
      if(metadata.quant_type!==kind)issues.push('quant_type_marker_mismatch');
      if(!['float16','bfloat16','float32'].includes(metadata.dtype))issues.push('unsupported_original_dtype');
      if(!BLOCKS.has(metadata.blocksize))issues.push('invalid_blocksize');
      if(metadata.shape?.length!==2 || count(metadata.shape)==null || count(metadata.shape)===0n)issues.push('expected_nonempty_linear_weight_shape');
      else logical=count(metadata.shape);
      if(logical!==null&&BLOCKS.has(metadata.blocksize)){
        const bytes=(logical+1n)/2n;
        scaleCount=(logical+BigInt(metadata.blocksize)-1n)/BigInt(metadata.blocksize);
        if(!weight || !['U8','F16','BF16','F32'].includes(weight.dtype) || weight.shape?.length!==2 || weight.shape[1]!==1 || BigInt(weight.byte_length)!==bytes)issues.push('packed_weight_dtype_shape_or_byte_capacity_mismatch');
        padding=bytes*8n-logical*4n;
        if(!absmax || absmax.dtype!==(nested?'U8':'F32') || absmax.shape?.length!==1 || count(absmax.shape)!==scaleCount)issues.push('absmax_dtype_or_block_cardinality_mismatch');
      }
      for(const {value:d} of declarations){
        if(d.bnb_4bit_quant_type!=null&&d.bnb_4bit_quant_type!==kind)issues.push('config_quant_type_mismatch');
        if(d.bnb_4bit_use_double_quant!=null&&d.bnb_4bit_use_double_quant!==!!nested)issues.push('config_nested_quantization_mismatch');
      }
    }
    if(!code || code.dtype!=='F32' || code.shape?.length!==1 || code.shape[0]!==16)issues.push('quant_map_must_be_F32_16');
    else if(!values(code))residuals.push('quant_map_values_not_decoded');
    else if(values(code).some((v,i)=>v!==(kind==='nf4'?NF4:FP4)[i]))issues.push('quant_map_differs_from_pinned_codebook');
    if(absmax&&!complete(absmax))residuals.push('absmax_payload_not_assessed');
    else if(absmax&&(!finite(absmax)||!nested&&Number(absmax.numerical_integrity.minimum_finite)<0))issues.push('invalid_absmax_values');
    const nestedAbs=take('.nested_absmax'),nestedMap=take('.nested_quant_map');
    if(nested){
      if(metadata.nested_dtype!=='float32'||metadata.nested_blocksize!==256||!Number.isFinite(metadata.nested_offset))issues.push('invalid_nested_quantization_metadata');
      if(!nestedAbs||nestedAbs.dtype!=='F32'||nestedAbs.shape?.length!==1||scaleCount!==null&&count(nestedAbs.shape)!==(scaleCount+255n)/256n)issues.push('nested_absmax_cardinality_or_dtype_mismatch');
      if(!nestedMap||nestedMap.dtype!=='F32'||nestedMap.shape?.length!==1||nestedMap.shape[0]!==256)issues.push('nested_quant_map_must_be_F32_256');
      for(const t of [nestedAbs,nestedMap])if(t){if(!complete(t))residuals.push(`${t.name}:payload_not_assessed`);else if(!finite(t))issues.push(`${t.name}:nonfinite_payload`);}
      if(complete(nestedAbs)&&Number(nestedAbs.numerical_integrity.minimum_finite)<0)issues.push('negative_nested_absmax');
    }else if(nestedAbs||nestedMap)issues.push('orphan_nested_quantization_tensors');
    if(weight&&!complete(weight))residuals.push('packed_weight_payload_not_assessed');
    return {name:prefix.replace(/\.weight$/,''),status:issues.length?'fail':residuals.length?'not_assessed':'pass',issues,residuals,
      quant_type:kind,bits:4,group_size:metadata?.blocksize??null,group_count:scaleCount?.toString()??null,input_features:metadata?.shape?.[1]??null,output_features:metadata?.shape?.[0]??null,nested_quantization:!!nested,metadata,
      logical_weight_element_count:logical?.toString()??null,logical_weight_bits:logical==null?null:(logical*4n).toString(),
      packed_weight_code_capacity:weight?(BigInt(weight.byte_length)*2n).toString():null,
      packed_weight_storage_bits:weight?(BigInt(weight.byte_length)*8n).toString():null,packing_padding_bits:padding?.toString()??null,
      scale_element_count:scaleCount?.toString()??null,zero_point_code_capacity:'0',packed_tensor_bytes:Object.values(bound).reduce((a,t)=>a+t.byte_length,0),
      quantization_payload_integrity:{schema:'deepbom.safetensors.quantization_payload_integrity.v1',status:issues.length?'fail':residuals.length?'partial':'assessed',
        tensors:Object.fromEntries(Object.entries(bound).map(([role,t])=>[role,{status:complete(byName.get(t.tensor_name))?'assessed_full_payload':'not_assessed_full_payload_unavailable',payload_sha256:t.payload_sha256}]))},
      tensors:bound,shard_paths:[...new Set(Object.values(bound).map(t=>t.shard_path).filter(Boolean))],
      packing_conservation_status:issues.length||padding==null?'invalid':padding===0n?'exact_no_padding':'exact_with_source_defined_padding'};
  });
  const valid=modules.filter(m=>m.status==='pass').length,invalid=modules.filter(m=>m.status==='fail').length;
  const aggregate=k=>modules.length&&modules.every(m=>m[k]!=null)?modules.reduce((a,m)=>a+BigInt(m[k]),0n).toString():null;
  const groups=[...new Set(modules.map(m=>m.group_size))];
  return {schema,status:configIssues.length||invalid?'fail':!modules.length||valid!==modules.length?'not_assessed':'assessed',
    method:'bitsandbytes',bits:markers.length?4:null,reason:markers.length?'':'No serialized NF4/FP4 QuantState was found; other bitsandbytes layouts are not assessed.',storage_word_bits:8,codes_per_storage_word:2,configuration_scope:'serialized_per_module_quant_state',zero_point_code_capacity:'0',group_size:groups.length===1?groups[0]:null,granularity:'per_block_weight',logical_group_axis:'flattened_weight',
    evidence_class:'OBSERVED/DERIVED_FROM_PINNED_FORMAT_SOURCE',source:BITSANDBYTES_SOURCE,
    source_files:[BITSANDBYTES_SOURCE,...BITSANDBYTES_AUXILIARY_SOURCES.map(f=>({...BITSANDBYTES_SOURCE,...f}))],
    declaration_count:declarations.length,declarations,config_issues:configIssues,module_count:modules.length,valid_module_count:valid,invalid_module_count:invalid,
    unassessed_module_count:modules.length-valid-invalid,modules,
    packing_conservation_status:modules.some(m=>m.packing_conservation_status==='invalid')?'invalid':modules.some(m=>m.packing_conservation_status==='exact_with_source_defined_padding')?'exact_with_source_defined_padding':'exact_no_padding',
    ...Object.fromEntries(['logical_weight_element_count','logical_weight_bits','packed_weight_code_capacity','packed_weight_storage_bits','packing_padding_bits','scale_element_count'].map(k=>[k,aggregate(k)])),
    packed_tensor_bytes:modules.reduce((a,m)=>a+m.packed_tensor_bytes,0),
    boundary:'Source-bound NF4/FP4 Linear4bit state validation: exact serialized QuantState JSON, fixed 16-entry codebook, weight capacity, flattened block scales and optional nested scale storage. Numeric scans of packed storage describe storage scalars, not reconstructed weights. Nested codebook values, reconstructed weights, calibration quality and runtime execution are not certified.'};
}
