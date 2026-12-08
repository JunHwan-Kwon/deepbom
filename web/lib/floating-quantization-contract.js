// Layout checks against source-pinned Transformers implementations. Does not
// infer that all producers with the same quant_method use these layouts.
export const FLOATING_QUANTIZATION_SOURCES = Object.freeze({
  fp8: {repository:'huggingface/transformers',commit:'8cb5963cc22174954e7dca2c0a3320b7dc2f4edc',path:'src/transformers/integrations/finegrained_fp8.py',sha256:'025851c6387b6e39fed03c289cdad68625ed05088296bac5de11c97f776560bc',layout:'FP8Linear E4M3FN weight and FP32 weight_scale_inv'},
  mxfp4: {repository:'huggingface/transformers',commit:'8cb5963cc22174954e7dca2c0a3320b7dc2f4edc',path:'src/transformers/integrations/mxfp4.py',sha256:'1af77052204fb66a6ccf1458e12e86fa0db3bad651daa83a73951a52a4807b55',layout:'Mxfp4GptOssExperts packed low/high E2M1 nibbles and unsigned exponent scales'},
});
const product=shape=>shape.reduce((n,v)=>n*BigInt(v),1n);
const shapeEqual=(a,b)=>Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((n,i)=>n===b[i]);
const record=t=>t?{tensor_name:t.name,shard_path:t.shard_path??null,dtype:t.dtype,shape:[...t.shape],byte_length:t.byte_length}:null;
export function buildFloatingQuantizationContract(method,declarations,tensors,config,schema){
  const configs=declarations.map(d=>d.value),cfg=configs[0],source=FLOATING_QUANTIZATION_SOURCES[method];
  const signatures=new Set(configs.map(c=>JSON.stringify(c))),issues=[];
  if(signatures.size!==1)issues.push('multiple_quantization_declarations_require_unambiguous_source_binding');
  const byName=new Map();for(const t of tensors){if(byName.has(t.name))issues.push(`duplicate_tensor_name:${t.name}`);byName.set(t.name,t);}
  const candidates=method==='mxfp4'?tensors.filter(t=>t.name.endsWith('_blocks')):tensors.filter(t=>t.dtype==='F8_E4M3');
  const modules=candidates.map(weight=>{
    const errors=[],limits=[];let scale,logicalShape,groupSize,scaleShape;
    if(method==='mxfp4'){
      scale=byName.get(weight.name.replace(/_blocks$/,'_scales'));
      if(config?.model_type!=='gpt_oss'||!/(gate_up_proj|down_proj)_blocks$/.test(weight.name))limits.push('producer_not_bound_to_gpt_oss_expert_layout');
      if(weight.dtype!=='U8'||weight.shape.length!==4||weight.shape.at(-1)!==16)limits.push('not_source_bound_gpt_oss_16_byte_blocks');
      scaleShape=weight.shape.slice(0,-1);groupSize=32;
      logicalShape=[...weight.shape.slice(0,-2),weight.shape.at(-2)*32];
      if(scale&&scale.dtype!=='U8')limits.push('exponent_scale_dtype_not_source_bound_u8');
    }else{
      scale=byName.get(weight.name.replace(/\.weight$/,'.weight_scale_inv'));
      const block=cfg.weight_block_size;
      if(!weight.name.endsWith('.weight')||weight.shape.length!==2)limits.push('not_source_bound_2d_fp8_linear_weight');
      if(!Array.isArray(block)||block.length!==2||block.some(n=>!Number.isSafeInteger(n)||n<=0))limits.push('missing_or_invalid_block_shape');
      else{scaleShape=weight.shape.map((d,i)=>Math.ceil(d/block[i]));groupSize=block[0]*block[1];}
      if(cfg.scale_fmt&&cfg.scale_fmt!=='float32')limits.push('declared_scale_encoding_requires_another_rule');
      if(scale&&scale.dtype!=='F32')limits.push('scale_dtype_not_source_bound_fp32');
      if(!scale)limits.push('no_explicit_scale_pair_for_source_bound_linear_layout');
      logicalShape=[...weight.shape];
    }
    if(!limits.length){if(!scale)errors.push('required_scale_tensor_missing');else if(!shapeEqual(scale.shape,scaleShape))errors.push('scale_shape_mismatch');}
    const status=limits.length?'not_assessed_source_variant':errors.length?'fail':'pass';
    const logical=status==='pass'?product(logicalShape):null;
    return {name:weight.name,status,issues:errors,residuals:limits,bits:method==='mxfp4'?4:8,
      logical_shape:logicalShape,group_size:groupSize??null,expected_scale_shape:scaleShape??null,
      logical_weight_element_count:logical===null?null:String(logical),packed_weight_code_capacity:logical===null?null:String(logical),
      logical_weight_bits:logical===null?null:String(logical*BigInt(method==='mxfp4'?4:8)),
      packed_weight_storage_bits:String(BigInt(weight.byte_length)*8n),packing_padding_bits:status==='pass'?'0':null,
      packing_conservation_status:status==='pass'?'exact_no_padding':'not_assessed',
      packed_tensor_bytes:weight.byte_length+(scale?.byte_length??0),
      input_features:logicalShape.at(-1),output_features:logicalShape.at(-2),
      group_count:scale?Number(product(scale.shape)):null,zero_point_code_capacity:'0',
      scale_element_count:scale?String(product(scale.shape)):null,
      tensors:{weight:record(weight),scales:record(scale)},
      formula:method==='mxfp4'?'E2M1(low/high nibble) * 2^(unsigned_scale - 127); 16 bytes -> 32 values':'E4M3FN weight[row,col] * FP32 weight_scale_inv[floor(row/block_rows),floor(col/block_cols)]',
      payload_values_assessed:false};
  });
  if(!modules.length)issues.push('no_source_layout_candidates');
  const valid=modules.filter(m=>m.status==='pass'),bad=modules.filter(m=>m.status==='fail'),unassessed=modules.length-valid.length-bad.length;
  const sum=key=>String(valid.reduce((n,m)=>n+BigInt(m[key]??0),0n));
  return {schema,status:issues.length||unassessed?'partial':bad.length?'fail':'assessed',method,source,source_files:[source],
    evidence_class:'OBSERVED/DERIVED_FROM_PINNED_FORMAT_SOURCE',bits:method==='mxfp4'?4:8,
    granularity:method==='mxfp4'?'per_32_value_exponent_block':'per_2d_weight_block',configuration_scope:'explicit_producer_layout',
    storage_word_bits:8,codes_per_storage_word:method==='mxfp4'?2:1,group_size:method==='mxfp4'?32:null,logical_group_axis:method==='mxfp4'?'last_axis':'row_and_column_blocks',
    packed_tensor_bytes:valid.reduce((n,m)=>n+m.packed_tensor_bytes,0),
    logical_weight_bits:sum('logical_weight_bits'),packed_weight_storage_bits:sum('packed_weight_storage_bits'),packing_padding_bits:'0',
    packing_conservation_status:valid.length===modules.length&&!issues.length?'exact_no_padding':'partial',zero_point_code_capacity:'0',
    module_count:modules.length,valid_module_count:valid.length,invalid_module_count:bad.length,unassessed_module_count:unassessed,
    logical_weight_element_count:sum('logical_weight_element_count'),packed_weight_code_capacity:sum('packed_weight_code_capacity'),scale_element_count:sum('scale_element_count'),
    modules,config_issues:issues,
    boundary:'Validates only tensor identity, dtype, shape, scale ownership and code capacity for the pinned producer layout. Partial coverage is explicit. Actual values, scale validity and reconstructed-weight statistics require a full payload scan; runtime behavior and calibration quality are not established.'};
}
