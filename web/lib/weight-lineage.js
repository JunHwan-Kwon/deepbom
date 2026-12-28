import {anchoredParameterPairs} from './model-ordered-diff.js';
import {validateProfileObservation} from './lineage-profile-validation.js';
import {compareStoredScalar} from './lineage-payload.js';
import {ggufMethod,compareGguf,readImportance} from './gguf-lineage.js';
import {fp8Method,fp8ScaleName,compareFp8} from './fp8-lineage.js';
import {LINEAGE_METHODS,producerMethod,lineageProfile} from './lineage-profiles.js';
import {compareProducerArithmetic} from './onnx-producer-arithmetic.js';
import {onnxTransformContext,onnxTransformMatches,evaluateConvTransform,softmaxUpgradeControls} from './onnx-lineage-transforms.js';
import {onnxLineageContracts,compareExactIntegerSources} from './onnx-lineage-contracts.js';
import {exactAxisPermutation} from './weight-permutation.js';
import {genericLineageSources,tfliteAffineContracts} from './lineage-sources.js';
import {bindLineageDeclaration} from './lineage-declaration.js';
import {weightSimilarity,roundFloatingValue,weightRegions,StreamingWeightSimilarity} from './weight-similarity.js';
import {graphFromAnalysis,compareGraphs} from './model-search-graph.js';
import { onnxNumericTensorSources } from '../onnx.js';
import { canonicalJson } from './report-utils.js';
import { sha256TextHex } from './sha256-sync.js';
import { hashSource, readBytes, verifySourceAfterRead } from './numerical-ir/weight-sources.js';

export const WEIGHT_LINEAGE_SCHEMA = 'deepbom.weight_lineage.v1';
const METHODS = new Set(LINEAGE_METHODS);
const fp32Method=method=>producerMethod(method)||['nearest_even_fp32','symmetric_int8_range'].includes(method);
const BOUNDARY = 'Exhaustive comparison of the reported paired tensor values under an explicit conversion hypothesis. Numerical consistency does not authenticate publisher identity, prove historical derivation, or establish graph equivalence, accuracy, calibration quality or regulatory approval. Unpaired and unassessed tensors remain outside the conclusion.';
const shapeEqual = (a,b) => canonicalJson(a) === canonicalJson(b);
const standard = op => op.standard_domain === true || ['', 'ai.onnx'].includes(op.domain);
const count = shape => {
  if (!Array.isArray(shape) || shape.some(d => !Number.isSafeInteger(d) || d < 0)) return null;
  const n = shape.reduce((a,d) => a * BigInt(d), 1n);
  return n <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(n) : null;
};
const attr = (op,name,fallback) => {
  const a = op.onnx_attributes?.find(a => a.name === name);
  return a ? a.int_value ?? a.float_value ?? fallback : fallback;
};
function uniqueMap(rows, key) {
  const map = new Map();
  for (const row of rows) { const k = key(row); map.set(k, map.has(k) ? null : row); }
  return map;
}
function sources(bytes,analysis) {
  const constants=new Map((analysis?.ops||[]).filter(op=>standard(op)&&op.name==='Constant'&&op.output_names?.length===1).map(op=>[`main_graph/node:${op.index}/attribute:value`,op]));
  const rows = onnxNumericTensorSources(bytes).map(row=>{
    const op=constants.get(row.scope);
    return op?{...row,name:op.output_names[0],scope:'main_graph',role:'graph_initializer',serialized_scope:row.scope,serialized_role:row.role}:row;
  });
  return { rows, main: uniqueMap(rows.filter(r => r.scope === 'main_graph' && r.role === 'graph_initializer'), r => r.name) };
}
async function decode(source) {
  if (!source) return {reason:'missing_or_ambiguous_initializer'};
  const n = count(source.shape);
  if (n == null || n > 100_000_000) return {reason:'tensor_exceeds_explicit_100m_value_limit'};
  if (!['FLOAT32','FLOAT16','BFLOAT16','FLOAT64','INT8','UINT8','INT16','UINT16','INT32','INT64','UINT64'].includes(source.dtype)&&!/^Q|^IQ|^TQ|^MXFP|^NVFP/.test(source.dtype)) return {reason:'numeric_encoding_not_supported'};
  const values = new Float64Array(n); let i = 0, nonfinite = 0, unsafeInteger = false;
  const result = await source.visit(v => {
    if (i >= n) throw Error('Initializer decoder exceeded shape cardinality.');
    if(['INT64','UINT64'].includes(source.dtype)&&!Number.isSafeInteger(Number(v)))unsafeInteger=true;
    values[i++] = Number(v); if (!Number.isFinite(Number(v))) nonfinite++;
  });
  if(unsafeInteger)return {reason:'integer_outside_exact_binary64_range'};
  if (!result.ok || i !== n) return {reason:result.reason || 'incomplete_initializer_values'};
  return {values,nonfinite,decoding:{representation:result.representation||'stored_scalar',payload_sha256:result.payload_sha256||null,invalid_encoding_count:result.invalid_encoding_count||0}};
}
function quantizationPorts(op){
  if(standard(op))return ({QuantizeLinear:[1,2],DequantizeLinear:[1,2],QLinearConv:[1,2,4,5,6,7],QLinearMatMul:[1,2,4,5,6,7]}[op.name]||[]);
  if(op.domain!=='com.microsoft'||op.onnx_imported_opset!==1)return [];
  if(op.name==='QGemm')return [1,2,4,5,7,8];
  if(['QLinearAdd','QLinearMul'].includes(op.name))return [1,2,4,5,6,7];
  if(['QLinearAveragePool','QLinearGlobalAveragePool'].includes(op.name))return [1,2,3,4];
  if(op.name==='QLinearConcat')return op.input_names.map((_,i)=>i).filter(i=>i<2||(i-2)%3!==0);
  return [];
}
const qgemm=op=>op.domain==='com.microsoft'&&op.onnx_imported_opset===1&&op.name==='QGemm';
const normalizedOperatorName=op=>(standard(op)&&['Conv','MatMul','Gemm','QLinearConv','QLinearMatMul'].includes(op.name)||qgemm(op))?op.graph_node_name.replace(/^fused /,'').replace(/_quant$/,''):op.graph_node_name;
function auxiliary(analysis,extraPorts=new Map()) {
  const names = new Set();
  for(const [op,ports] of extraPorts)for(const index of ports)if(op.input_names[index])names.add(op.input_names[index]);
  for (const b of analysis.onnx_quantization_binding?.bindings || []) {
    if (b.scale_tensor_name) names.add(b.scale_tensor_name);
    if (b.zero_point_tensor_name) names.add(b.zero_point_tensor_name);
  }
  for(const op of analysis.ops||[])for(const index of quantizationPorts(op))if(op.input_names[index])names.add(op.input_names[index]);
  // Preserve explicit graph references even when binding validation failed.
  for (const op of analysis.ops || []) if (standard(op)) {
    if (['QuantizeLinear','DequantizeLinear'].includes(op.name)) op.input_names.slice(1,3).forEach(n => n && names.add(n));
    if (['QLinearConv','QLinearMatMul'].includes(op.name)) [1,2,4,5,6,7].forEach(i => op.input_names[i] && names.add(op.input_names[i]));
  }
  // An initializer is auxiliary only when every use is a quantization
  // parameter. Shared bias/weight/activation uses must be compared normally.
  for (const op of analysis.ops || []) for (const [index,name] of (op.input_names || []).entries()) {
    const parameterSlots=[...quantizationPorts(op),...(extraPorts.get(op)||[])];
    if(!parameterSlots.includes(index))names.delete(name);
  }
  for(const output of analysis.outputs || [])names.delete(output.name);
  return names;
}
function weightUses(analysis) {
  const producers = uniqueMap(analysis.ops || [], op => op.output_names?.length === 1 ? op.output_names[0] : '\0' + op.index);
  const result = new Map(), tensors=new Map((analysis.tensors||[]).map(t=>[t.index,t.name]));
  for (const op of analysis.ops || []) {
    if (analysis.format!=='tflite'&&!standard(op)&&!qgemm(op)) continue;
    const slots = {CONV_2D:[1,2],DEPTHWISE_CONV_2D:[1,2],FULLY_CONNECTED:[1,2],TRANSPOSE_CONV:[1,3],BatchNormalization:[1,2], QGemm:[3,6], Conv:[1,2], ConvTranspose:[1,2], Gemm:[1,2], MatMul:[1], QLinearConv:[3,8], QLinearMatMul:[3], MatMulInteger:[1]}[op.name] || [];
    for (const [position,slot] of slots.entries()) {
      let name = op.input_names?.[slot] ?? tensors.get(op.inputs?.[slot]); if (!name) continue;
      const dq = producers.get(name);
      if (dq?.name === 'DequantizeLinear' && standard(dq)) name = dq.input_names[0];
      const use = {op, role:position === 0 ? op.name==='BatchNormalization'?'other_initializer':'weight' : 'bias'};
      if (!result.has(name)) result.set(name, []);
      result.get(name).push(use);
    }
  }
  return result;
}
function contracts(analysis) {
  const map = new Map();
  for (const b of analysis.onnx_quantization_binding?.bindings || []) {
    const rows = map.get(b.tensor_name) || []; rows.push(b); map.set(b.tensor_name,rows);
  }
  return map;
}
async function augmentOnnxContracts(analysis,map,sources,{method}={}) {
  const traced=await onnxLineageContracts(analysis,sources,decode);
  for(const [name,rows] of traced.bindings)map.set(name,[...(map.get(name)||[]),...rows]);
  for(const op of analysis.ops||[]){
    if(standard(op)&&op.name==='QLinearConv'&&op.input_names[8]&&sources.get(op.input_names[8])?.dtype==='INT32'){
      if(sources.get(op.input_names[1])?.dtype!=='FLOAT32'||sources.get(op.input_names[4])?.dtype!=='FLOAT32')continue;
      const a=await decode(sources.get(op.input_names[1])),w=await decode(sources.get(op.input_names[4]));
      if(a.reason||w.reason||a.values.length!==1||!w.values.length)continue;
      const scales=Array.from(w.values,v=>fp32Method(method)?Math.fround(a.values[0]*v):a.values[0]*v),name=op.input_names[8];
      const row={status:'pass',scale_values:scales,zero_point_values:scales.map(()=>0),axis:scales.length===1?null:0,parameterization:scales.length===1?'per_tensor':'per_axis',block_size:null,scale_tensor_shape:scales.length===1?[]:[scales.length],derivation:{operator:'QLinearConv',scale_inputs:[op.input_names[1],op.input_names[4]],formula:'input_scale * weight_scale',rounding:fp32Method(method)?'binary32':'binary64'}};
      const rows=map.get(name)||[];rows.push(row);map.set(name,rows);
    }
    if(qgemm(op)&&attr(op,'alpha',1)===1){
      const weight=sources.get(op.input_names[3]),ws=sources.get(op.input_names[4]),wz=sources.get(op.input_names[5]);
      if(!weight||weight.shape.length!==2||!['INT8','UINT8'].includes(weight.dtype)||ws?.dtype!=='FLOAT32'||ws.shape.length>1||wz&&(wz.dtype!==weight.dtype||wz.shape.length>1))continue;
      const w=await decode(ws),z=wz?await decode(wz):{values:[0]};
      if(w.reason||z.reason||!w.values.length||![1,w.values.length].includes(z.values.length))continue;
      const scales=Array.from(w.values),zeros=scales.map((_,i)=>z.values[z.values.length===1?0:i]),axis=attr(op,'transB',0)?0:1;
      if(scales.length!==1&&scales.length!==weight.shape[axis])continue;
      const source='https://github.com/microsoft/onnxruntime/blob/v1.23.2/docs/ContribOperators.md#com.microsoft.QGemm';
      const row={status:'pass',scale_values:scales,zero_point_values:zeros,axis:scales.length===1?null:axis,parameterization:scales.length===1?'per_tensor':'per_axis',block_size:null,scale_tensor_shape:ws.shape,derivation:{operator:'QGemm',domain:'com.microsoft',opset:1,alpha:1,transB:attr(op,'transB',0),source}};
      const name=op.input_names[3];map.set(name,[...(map.get(name)||[]),row]);
      const bias=sources.get(op.input_names[6]),as=sources.get(op.input_names[1]);
      if(bias?.dtype!=='INT32'||as?.dtype!=='FLOAT32'||as.shape.length>1)continue;
      const a=await decode(as);if(a.reason||a.values.length!==1)continue;
      const biasScales=scales.map(v=>fp32Method(method)?Math.fround(a.values[0]*v):a.values[0]*v);
      const biasRow={...row,scale_values:biasScales,zero_point_values:biasScales.map(()=>0),axis:scales.length===1?null:bias.shape.length-1,derivation:{...row.derivation,formula:'input_scale * weight_scale (alpha=1)',rounding:fp32Method(method)?'binary32':'binary64'}};
      map.set(bias.name,[...(map.get(bias.name)||[]),biasRow]);
    }
    if(op.domain==='com.microsoft'&&op.onnx_imported_opset===1&&['QLinearAdd','QLinearMul'].includes(op.name))for(const port of [0,3]){
      const name=op.input_names[port];if(!sources.has(name))continue;
      const scale=await decode(sources.get(op.input_names[port+1])),zero=await decode(sources.get(op.input_names[port+2]));
      if(scale.reason||zero.reason||scale.values.length!==1||zero.values.length!==1)continue;
      const row={status:'pass',scale_values:Array.from(scale.values),zero_point_values:Array.from(zero.values),axis:null,parameterization:'per_tensor',block_size:null,scale_tensor_shape:[],derivation:{domain:op.domain,operator:op.name,opset:1,source:'https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md'}};
      const rows=map.get(name)||[];rows.push(row);map.set(name,rows);
    }
  }
  return traced.parameterPorts;
}
function affine(rows, source) {
  // A singleton []/[1] discrepancy is retained as a schema caution. It
  // does not make the one decoded scale/zero pair numerically ambiguous.
  const singletonEquivalent=r=>r.status==='fail'&&r.reasons?.length===1
    &&r.reasons[0]==='scale_zero_point_shape_mismatch'
    &&r.scale_values?.length===1&&r.zero_point_values?.length===1
    &&[[],[1]].some(shape=>shapeEqual(r.scale_tensor_shape,shape))
    &&[[],[1]].some(shape=>shapeEqual(r.zero_point_tensor_shape,shape));
  if (!rows?.length || rows.some(r => r.status !== 'pass'&&!singletonEquivalent(r))) return {reason:'missing_or_invalid_affine_contract'};
  const normalized = rows.map(r => ({scales:r.scale_values,zero_points:r.zero_point_values,axis:r.axis,parameterization:r.parameterization,block_size:r.block_size,scale_shape:r.scale_tensor_shape}));
  if (normalized.some(r => !shapeEqual(r, normalized[0]))) return {reason:'conflicting_affine_consumers'};
  const c = normalized[0], range = {INT8:[-128,127],UINT8:[0,255],INT16:[-32768,32767],UINT16:[0,65535],INT32:[-2147483648,2147483647]}[source.dtype];
  if (!range || !c.scales?.length || c.scales.some(s => !Number.isFinite(s) || s <= 0)
    || c.zero_points?.length !== c.scales.length || c.zero_points.some(z => !Number.isSafeInteger(z) || z < range[0] || z > range[1])) return {reason:'incomplete_affine_parameters'};
  let stride = 1;
  if (c.parameterization === 'per_axis') {
    if (!Number.isSafeInteger(c.axis) || c.axis < 0 || c.axis >= source.shape.length || c.scales.length !== source.shape[c.axis]) return {reason:'invalid_affine_axis'};
    stride = source.shape.slice(c.axis+1).reduce((a,d)=>a*d,1);
  } else if (c.parameterization !== 'per_tensor' || c.scales.length !== 1) return {reason:'blocked_affine_requires_separate_alignment'};
  return {...c,contract_cautions:rows.filter(singletonEquivalent).map(r=>({op_index:r.op_index,reason:'singleton_scale_zero_point_shape_mismatch',schema_status:'fail',numeric_interpretation:'one_decoded_affine_pair'})),derivation:rows.map(r=>r.derivation).filter(Boolean),range,index:i => c.scales.length === 1 ? 0 : Math.floor(i/stride) % c.scales.length};
}
function nearestEven(x) { if(!Number.isFinite(x))return x; const f = Math.floor(x), d = x-f; return d < .5 ? f : d > .5 ? f+1 : f%2 === 0 ? f : f+1; }
// The FP32/FP64 inputs are exact binary rationals. Resolve threshold/tie cases
// with integers instead of widening the half-step acceptance interval.
const doubleView = new DataView(new ArrayBuffer(8));
function dyadic(x) {
  doubleView.setFloat64(0,x,false);
  const bits = doubleView.getBigUint64(0,false), exponent = Number(bits>>52n & 2047n);
  let mantissa = bits & ((1n<<52n)-1n);
  if (exponent) mantissa |= 1n<<52n;
  return {n:bits>>63n ? -mantissa : mantissa,e:exponent ? exponent-1075 : -1074};
}
function exactNearest(w,s,z) {
  const a=dyadic(w), b=dyadic(s), e=Math.min(a.e,b.e);
  const numerator=a.n<<BigInt(a.e-e), denominator=b.n<<BigInt(b.e-e);
  const negative=numerator<0n, abs=negative?-numerator:numerator;
  let q=abs/denominator, rem=abs%denominator;
  if(2n*rem>denominator || 2n*rem===denominator && q%2n)q++;
  return Number(negative?-q:q)+z;
}
function fp32Quotient(x,scale){
  const approximate=x/scale,rounded=Math.fround(approximate);
  // Only code-decision neighborhoods need the exact rational slow path.
  if(!Number.isFinite(approximate)||Math.abs(Math.abs(approximate-Math.trunc(approximate))-.5)>2**-22*Math.max(1,Math.abs(approximate)))return rounded;
  const a=dyadic(Math.abs(x)),b=dyadic(scale),e=a.e-b.e;let n=a.n,d=b.n;
  if(e>=0)n<<=BigInt(e);else d<<=BigInt(-e);if(!n)return x<0?-0:0;
  let top=n.toString(2).length-d.toString(2).length;
  if(top>=0?n<(d<<BigInt(top)):(n<<BigInt(-top))<d)top--;
  const step=Math.max(-149,top-23);if(step>=0)d<<=BigInt(step);else n<<=BigInt(-step);
  let q=n/d;const rem=n%d;if(rem*2n>d||rem*2n===d&&q%2n)q++;
  const value=Number(q)*2**step;return x<0?-value:value;
}
export function fp16Risk(values) {
  const result={value_count:values.length,finite_count:0,nonfinite_count:0,exceeds_max_finite_count:0,
    overflow_to_infinity_count:0,underflow_to_zero_count:0,rounded_subnormal_count:0,examples:[],
    method:'IEEE binary16 round-to-nearest ties-to-even; subnormals retained. A backend that flushes subnormals has an additional, separately reported risk.'};
  for (let i=0;i<values.length;i++) {
    const a=Math.abs(values[i]); if(!Number.isFinite(a)){result.nonfinite_count++;continue;}result.finite_count++;
    if(a>65504)result.exceeds_max_finite_count++;
    const kind=a>=65520?'overflow_to_infinity':a>0&&a<=2**-25?'underflow_to_zero':a>2**-25&&a<2**-14-2**-25?'rounded_subnormal':null;
    if(kind){result[kind+'_count']++;if(result.examples.length<16)result.examples.push({index:i,value:values[i],kind});}
  }
  return result;
}
function compare(a,b,q,{method,folded=false,floatFormat=null,includeSimilarity=true}={}) {
  let exceeded=0, rounding=0, saturated=0, nonfinite=0, maxError=0, maxSteps=0;
  const examples=[];
  for(let i=0;i<a.length;i++){
    const x=a[i], y=b[i];if(!Number.isFinite(x)||!Number.isFinite(y)){nonfinite++;continue;}
    let reconstructed=y, limit=0, expected=floatFormat?roundFloatingValue(x,floatFormat):x, scale=null, zeroPoint=null;
    if(q){
      const j=q.index(i);scale=q.scales[j];zeroPoint=q.zero_points[j];
      reconstructed=(y-zeroPoint)*scale;limit=scale/2;
      const quotient=fp32Method(method)?fp32Quotient(x,scale):x/scale, tentative=nearestEven(quotient);
      const nearTie=Math.abs(Math.abs(quotient-Math.trunc(quotient))-.5)<=8*Number.EPSILON*Math.max(1,Math.abs(quotient));
      expected=(nearTie&&!fp32Method(method)?exactNearest(x,scale,zeroPoint):tentative+zeroPoint);
      if(expected<q.range[0]||expected>q.range[1])saturated++;
      expected=Math.max(q.range[0],Math.min(q.range[1],expected));
      if(y!==expected)rounding++;
    }
    const error=Math.abs(x-reconstructed);maxError=Math.max(maxError,error);
    if(scale)maxSteps=Math.max(maxSteps,error/scale);
    // Binary64 operations are exact enough away from a decision boundary.
    // At the boundary, compare exact dyadic rationals without tolerance.
    let over=error>limit;
    if(q && Math.abs(error-limit)<=8*Number.EPSILON*Math.max(Math.abs(x),Math.abs(reconstructed),scale)){
      const wx=dyadic(x), ss=dyadic(scale), e=Math.min(wx.e,ss.e);
      let d=(wx.n<<BigInt(wx.e-e))-BigInt(y-zeroPoint)*(ss.n<<BigInt(ss.e-e));if(d<0n)d=-d;
      over=2n*d>(ss.n<<BigInt(ss.e-e));
    }
    if(floatFormat)over=!Object.is(y,expected);
    if(over)exceeded++;
    if((over||q&&y!==expected)&&examples.length<16){
      const numeric={reconstructed,absolute_error:error,half_step:limit};
      const outside=Object.keys(numeric).filter(key=>!Number.isFinite(numeric[key]));
      examples.push({index:i,baseline:x,candidate:y,...Object.fromEntries(Object.entries(numeric).map(([key,value])=>[key,Number.isFinite(value)?value:null])),scale,zero_point:zeroPoint,expected_quantized:q?expected:null,
        ...(outside.length?{outside_binary64_range:outside}:{})});
    }
  }
  const observational=['fine_tune','distillation'].includes(method);
  const isConversion=['nearest_even','nearest_even_fp32','symmetric_int8_range'].includes(method);
  const hypothesis=(q||floatFormat||observational) && !isConversion?'not_assessed':nonfinite?'not_assessed':(q&&fp32Method(method)?rounding:exceeded||rounding)?'out_of_bound':'match';
  return {status:hypothesis,reason:(q||floatFormat||observational)&&!isConversion?'half_step_not_a_valid_derivation_test_for_'+method:nonfinite?'nonfinite_values':null,
    compared_value_count:String(a.length),half_step_exceeded_count:q?String(exceeded):null,
    different_value_count:q?null:String(exceeded),rounding_mismatch_count:q?String(rounding):null,
    saturated_reference_count:q?String(saturated):null,nonfinite_count:String(nonfinite),
    maximum_absolute_error:Number.isFinite(maxError)?maxError:null,maximum_error_steps:q&&Number.isFinite(maxSteps)?maxSteps:null,
    numerical_similarity:includeSimilarity?weightSimilarity(a,b,{reconstruct:q?(v,i)=>(v-q.zero_points[q.index(i)])*q.scales[q.index(i)]:null}):null,
    affine_arithmetic:q?{quotient:fp32Method(method)?'IEEE binary32 division, then nearest-even integer rounding':'exact binary-rational quotient',half_step:fp32Method(method)?'reported as an observation; code conformance determines this explicitly selected contract':'strict decision bound'}:null,
    floating_conversion:floatFormat?{destination:floatFormat,rounding:'nearest_even',subnormals:'preserved',signed_zero:'preserved'}:null,
    arithmetic:fp32Method(method)?'Explicit FP32 quotient and nearest-even code conformance; strict half-step residuals retained separately':folded?'FP32 rounded Conv-BatchNorm fold, then exact binary-rational half-step decision':'Serialized numeric values; exact binary-rational half-step and ties-to-even boundary decisions',
    examples};
}
function symmetricRangeContract(values,q) {
  if(q.range[0]!==-128||q.range[1]!==127||q.zero_points.some(z=>z!==0))return {reason:'requires_symmetric_int8_zero_point_zero'};
  const maxima=q.scales.map(()=>0);
  for(let i=0;i<values.length;i++){
    if(!Number.isFinite(values[i]))return {reason:'nonfinite_reference_values'};
    const j=q.index(i);maxima[j]=Math.max(maxima[j],Math.abs(values[i]));
  }
  const scales=maxima.map(v=>v===0?1:v/127);
  if(scales.some((v,i)=>!Number.isFinite(v)||v<=0||Math.fround(v)!==q.scales[i]))return {reason:'reference_range_scale_does_not_round_to_serialized_scale'};
  return {...q,scales,range:[-127,127],formula:'binary64 max(abs(reference[channel])) / 127; zero range uses 1',serialized_scales:q.scales};
}
function compareRange(values,codes,q) {
  const range=symmetricRangeContract(values,q);
  if(range.reason)return {status:'not_assessed',reason:range.reason};
  const result=compare(values,codes,range,{method:'nearest_even'});
  return {...result,range_scale_contract:{formula:range.formula,arithmetic:'binary64 scale followed by exact nearest-even quotient decision',scales:range.scales,serialized_scales:q.scales,serialized_scale_check:'all reconstructed scales round exactly to the serialized binary32 values',parameterization:q.parameterization,axis:q.axis},
    arithmetic:'Reference-derived symmetric INT8 range scale before binary32 serialization; no candidate-dependent fitting'};
}
function arithmeticDiagnostic(result,method){
  return {method,status:result.status,reason:result.reason||null,compared_value_count:result.compared_value_count||'0',rounding_mismatch_count:result.rounding_mismatch_count??null,half_step_exceeded_count:result.half_step_exceeded_count??null,
    ...(result.range_scale_contract?{range_scale_contract:result.range_scale_contract}:{})};
}
async function compareWindows(base,source,{method,signal,onProgress}={}) {
  const n=count(base.shape),metrics=new StreamingWeightSimilarity(),size=1_048_576;
  const floatFormat=['FLOAT32','FLOAT64'].includes(base.dtype)&&['FLOAT16','BFLOAT16'].includes(source.dtype)?source.dtype:null;
  const supported=base.dtype===source.dtype||floatFormat;
  let result=null,risk=null;
  for(let start=0;start<n;start+=size){
    signal?.throwIfAborted();const length=Math.min(size,n-start),a=await base.readWindow(start,length),b=await source.readWindow(start,length);
    if(a.reason||b.reason)return {status:'not_assessed',reason:a.reason||b.reason,partial_numerical_similarity:metrics.finish()};
    for(let i=0;i<length;i++)metrics.add(a.values[i],b.values[i]);
    if(base.dtype==='FLOAT32'){const part=fp16Risk(a.values);if(!risk)risk={...part,examples:[],value_count:0,finite_count:0,nonfinite_count:0,exceeds_max_finite_count:0,overflow_to_infinity_count:0,underflow_to_zero_count:0,rounded_subnormal_count:0};for(const key of Object.keys(risk).filter(k=>k.endsWith('_count')))risk[key]+=part[key];for(const item of part.examples)if(risk.examples.length<16)risk.examples.push({...item,index:item.index+start});}
    const chunk=compare(a.values,b.values,null,{method,floatFormat,includeSimilarity:false});
    if(!result)result={...chunk,examples:[],compared_value_count:'0',different_value_count:'0',nonfinite_count:'0',maximum_absolute_error:0};
    for(const key of ['compared_value_count','different_value_count','nonfinite_count'])result[key]=String(BigInt(result[key]||0)+BigInt(chunk[key]||0));
    result.maximum_absolute_error=Math.max(result.maximum_absolute_error||0,chunk.maximum_absolute_error||0);
    for(const item of chunk.examples)if(result.examples.length<16)result.examples.push({...item,index:item.index+start});
    if(chunk.status==='out_of_bound')result.status='out_of_bound';
    if(chunk.status==='not_assessed'){result.status='not_assessed';result.reason=chunk.reason;}
    onProgress?.({phase:'weight_values',completed:start+length,total:n});
  }
  if(!result)return {status:'not_assessed',reason:'empty_tensor'};
  result.numerical_similarity=metrics.finish();
  if(!supported){result.status='not_assessed';result.reason='conversion_requires_a_separate_numeric_contract';}
  else if(BigInt(result.nonfinite_count)>0n){result.status='not_assessed';result.reason='nonfinite_values';}
  else if(!['fine_tune','distillation'].includes(method)&&!(floatFormat&&!['nearest_even','nearest_even_fp32','symmetric_int8_range'].includes(method)))result.status=BigInt(result.different_value_count)>0n?'out_of_bound':'match';
  result.streaming={window_values:size,full_value_count:String(n)};result.fp16_risk=risk;
  return result;
}
function foldPlan(analysis, sourceMap) {
  const plans=new Map(), uses=weightUses(analysis), consumers=new Map();
  for(const op of analysis.ops||[])for(const n of op.input_names||[]){if(!consumers.has(n))consumers.set(n,[]);consumers.get(n).push(op);}
  for(const [name,bindings] of uses) {
    if(bindings.length!==1||bindings[0].role!=='weight'||bindings[0].op.name!=='Conv')continue;
    const conv=bindings[0].op, next=consumers.get(conv.output_names[0])||[];
    if(next.length!==1||next[0].name!=='BatchNormalization'||!standard(next[0]))continue;
    const bn=next[0];
    if(!Number.isInteger(bn.onnx_imported_opset)||bn.onnx_imported_opset<7||attr(bn,'spatial',1)!==1||attr(bn,'training_mode',0)!==0||bn.output_names.filter(Boolean).length!==1||analysis.outputs?.some(t=>t.name===conv.output_names[0]))continue;
    const parameters=bn.input_names.slice(1,5).map(n=>sourceMap.get(n));
    if(parameters.some(p=>!p)||parameters.some(p=>p.dtype!=='FLOAT32'||p.shape.length!==1))continue;
    plans.set(name,{conv,bn,parameters,epsilon:attr(bn,'epsilon',1e-5),bias:conv.input_names[2]||null});
  }
  return plans;
}
async function foldedValues(plan, source, sourceMap, method) {
  const w=await decode(source), params=await Promise.all(plan.parameters.map(decode)), bias=plan.bias?await decode(sourceMap.get(plan.bias)):null;
  if(w.reason||params.some(p=>p.reason||p.nonfinite)||bias?.reason||bias?.nonfinite)return {reason:'incomplete_batchnorm_fold_values'};
  const channels=source.shape[0], perChannel=w.values.length/channels;
  if(!channels||!Number.isSafeInteger(perChannel)||params.some(p=>p.values.length!==channels)||bias&&bias.values.length!==channels||!Number.isFinite(plan.epsilon)||plan.epsilon<0)return {reason:'invalid_batchnorm_fold_contract'};
  const output=new Float64Array(w.values.length), outBias=new Float64Array(channels);
  for(let c=0;c<channels;c++){
    const [gamma,beta,mean,variance]=params.map(p=>p.values[c]);
    if(variance+plan.epsilon<=0)return {reason:'invalid_batchnorm_variance'};
    // This is a stated, reproducible folding convention; another tool's
    // intermediate rounding is not silently accepted as the same convention.
    const factor=Math.fround(gamma/(fp32Method(method)?Math.fround(Math.sqrt(Math.fround(variance+Math.fround(plan.epsilon)))):Math.sqrt(variance+plan.epsilon)));
    for(let j=0;j<perChannel;j++)output[c*perChannel+j]=Math.fround(w.values[c*perChannel+j]*factor);
    const shifted=Math.fround((bias?bias.values[c]:0)-mean),product=shifted*factor;
    outBias[c]=Math.fround((fp32Method(method)?Math.fround(product):product)+beta);
  }
  return {values:output,bias:outBias,transformation:{kind:'conv_batchnorm_fold',conv:plan.conv.graph_node_name||plan.conv.index,batchnorm:plan.bn.graph_node_name||plan.bn.index,epsilon:plan.epsilon,parameters:plan.parameters.map(p=>p.name),rounding:fp32Method(method)?'variance-plus-epsilon, sqrt, factor, multiply and bias intermediates rounded to FP32':'factor and final weights/bias rounded to FP32'}};
}
export async function verifyWeightLineage({baselineSource,candidateSource,baselineAnalysis,candidateAnalysis,
  method='nearest_even',importanceSource=null,biasMethod=null,mapping=[],foldBatchNorm=false,declaration=null,controls=null,signal,onProgress}={}) {
  if(!METHODS.has(method))throw Error('Unknown lineage quantization method.');
  if(importanceSource&&method!=='gguf_scalar_production')throw Error('Importance matrices require the GGUF production profile.');
  if(ggufMethod(method)&&[baselineAnalysis?.format,candidateAnalysis?.format].some(f=>f!=='gguf'))throw Error('The GGUF encoder profile requires paired GGUF artifacts.');
  const importance=await readImportance(importanceSource,{signal});
  if(fp8Method(method)&&[baselineAnalysis?.format,candidateAnalysis?.format].some(f=>f!=='safetensors'))throw Error('The FP8 profile requires paired SafeTensors artifacts.');
  if(producerMethod(method)&&[baselineAnalysis?.format,candidateAnalysis?.format].some(f=>f!=='onnx'))throw Error('The INC profile requires paired ONNX artifacts.');
  if(![baselineAnalysis?.format,candidateAnalysis?.format].every(f=>['onnx','tflite','safetensors','gguf'].includes(f)))throw Error('Weight lineage supports ONNX, TFLite, SafeTensors and GGUF artifacts.');
  if(foldBatchNorm&&baselineAnalysis.format!=='onnx')throw Error('The explicit Conv-BatchNorm folding contract requires ONNX.');
  if(biasMethod!==null&&(!['nearest_even','nearest_even_fp32'].includes(biasMethod)||!['nearest_even','nearest_even_fp32','symmetric_int8_range'].includes(method)))throw Error('Bias arithmetic override requires a nearest-even conversion hypothesis.');
  if(!Array.isArray(mapping))throw Error('Lineage mapping must be an array.');
  const identityBytes=[0,0],identityTotal=(baselineSource.size??baselineSource.byteLength??0)+(candidateSource.size??candidateSource.byteLength??0);
  const progress=i=>({bytes})=>{identityBytes[i]=bytes;onProgress?.({phase:'identity',completed:identityBytes[0]+identityBytes[1],total:identityTotal});};
  const [baselineHash,candidateHash]=await Promise.all([hashSource(baselineSource,{signal,onProgress:progress(0)}),hashSource(candidateSource,{signal,onProgress:progress(1)})]);
  for(const [analysis,hash] of [[baselineAnalysis,baselineHash],[candidateAnalysis,candidateHash]])if(analysis.model_sha256&&analysis.model_sha256!==hash)throw Error('Lineage artifact identity mismatch.');
  const left=baselineAnalysis.format==='onnx'?sources(await readBytes(baselineSource),baselineAnalysis):await genericLineageSources(baselineSource,baselineAnalysis),right=candidateAnalysis.format==='onnx'?sources(await readBytes(candidateSource),candidateAnalysis):await genericLineageSources(candidateSource,candidateAnalysis);
  const usesLeft=weightUses(baselineAnalysis),usesRight=weightUses(candidateAnalysis),qs=candidateAnalysis.format==='tflite'?await tfliteAffineContracts(candidateSource,candidateAnalysis):contracts(candidateAnalysis),baseQs=baselineAnalysis.format==='tflite'?await tfliteAffineContracts(baselineSource,baselineAnalysis):contracts(baselineAnalysis);
  const portsRight=await augmentOnnxContracts(candidateAnalysis,qs,right.main,{method});
  const portsLeft=await augmentOnnxContracts(baselineAnalysis,baseQs,left.main,{method});
  const auxLeft=auxiliary(baselineAnalysis,portsLeft),auxRight=auxiliary(candidateAnalysis,portsRight);
  if(fp8Method(method))for(const r of right.main.values())if(r?.dtype==='F8_E4M3'&&right.main.has(fp8ScaleName(r.name,method)))auxRight.add(fp8ScaleName(r.name,method));
  const explicit=new Map(),reserved=new Set();
  for(const m of mapping){
    if(!m||Object.keys(m).some(k=>!['baseline','candidate'].includes(k))||!left.main.get(m.baseline)||!right.main.get(m.candidate)||explicit.has(m.candidate)||reserved.has(m.baseline))throw Error('Invalid, duplicate or ambiguous lineage mapping.');
    explicit.set(m.candidate,m.baseline);reserved.add(m.baseline);
  }
  const baselineGraph=graphFromAnalysis(baselineAnalysis),candidateGraph=graphFromAnalysis(candidateAnalysis);
  const structural=compareGraphs(baselineGraph,candidateGraph,{view:'compute_skeleton'});
  const tensorNames=a=>new Map((a.tensors||[]).map(t=>['tensor:'+t.index,t.name]));
  const ln=tensorNames(baselineAnalysis),rn=tensorNames(candidateAnalysis);
  const anchored=baselineAnalysis.format==='tflite'&&candidateAnalysis.format==='tflite'?new Map([...anchoredParameterPairs(baselineGraph,candidateGraph)].map(([c,b])=>[rn.get(c),ln.get(b)])):new Map();
  const nodePairs=new Map((structural.pairs||[]).filter(p=>p.basis==='unique_two_hop_neighborhood'||p.basis==='unique_width_independent_neighborhood').map(p=>[p.candidate,p.query]));
  const plans=foldBatchNorm?foldPlan(baselineAnalysis,left.main):new Map(), used=new Set(),rows=[],folds=new Map(),foldConsumed=new Set();
  const contexts=baselineAnalysis.format==='onnx'&&candidateAnalysis.format==='onnx' ? await Promise.all([onnxTransformContext(baselineAnalysis,left.main,decode),onnxTransformContext(candidateAnalysis,right.main,decode)]) : null;
  const transformedMatches=contexts?await onnxTransformMatches(...contexts):null;
  if(contexts)for(const [name,rows]of softmaxUpgradeControls(...contexts))if(!transformedMatches.direct.has(name))transformedMatches.direct.set(name,rows);
  for(const [name,source] of right.main) {
    signal?.throwIfAborted();if(auxRight.has(name))continue;
    let baseName=explicit.get(name), basis='explicit_tensor_mapping';
    if(!baseName&&anchored.has(name)&&left.main.get(anchored.get(name))&&!reserved.has(anchored.get(name))){baseName=anchored.get(name);basis='unique_input_anchored_graph_ports';}
    if(!baseName){
      const candidates=[name,name.replace(/_quantized$/,'')].filter((n,i,all)=>all.indexOf(n)===i&&left.main.get(n)&&!reserved.has(n));
      if(candidates.length===1){baseName=candidates[0];basis=baseName===name?'unique_exact_tensor_name':'unique_quantized_name_convention';}
      else if(!candidates.length){
        const use=usesRight.get(name);
        if(use?.length===1&&use[0].op.graph_node_name){
          const matches=[...usesLeft].filter(([n,u])=>!reserved.has(n)&&u.length===1&&u[0].role===use[0].role&&u[0].op.graph_node_name===normalizedOperatorName(use[0].op));
          if(matches.length===1){baseName=matches[0][0];basis='unique_operator_name_and_parameter_port';}
        }
        if(!baseName&&use?.length===1&&nodePairs.has(use[0].op.index)){
          const matches=[...usesLeft].filter(([n,u])=>!reserved.has(n)&&u.length===1&&u[0].role===use[0].role&&u[0].op.index===nodePairs.get(use[0].op.index));
          if(matches.length===1){baseName=matches[0][0];basis='unique_graph_neighborhood_and_parameter_port';}
        }
      }
    }
    let base=left.main.get(baseName), virtualFold=null,layout=null;
    const use=usesRight.get(name),boundPlan=foldBatchNorm&&use?.length===1?transformedMatches?.plans.get(use[0].op.index):null;
    const retainedConv=use?.length===1&&transformedMatches?.pair.has(use[0].op.index)&&!transformedMatches.plans.has(use[0].op.index)&&contexts[0].analysis.ops.find(o=>o.index===transformedMatches.pair.get(use[0].op.index))?.name==='Conv';
    if(boundPlan&&!explicit.has(name)&&!reserved.has(boundPlan.weight)&&['weight','bias'].includes(use[0].role)){
      const bias=use[0].role==='bias';baseName=bias?(boundPlan.bias||boundPlan.weight+'::folded_zero_bias'):boundPlan.weight;
      base=bias?{name:baseName,dtype:'FLOAT32',shape:[left.main.get(boundPlan.weight).shape[0]]}:left.main.get(baseName);
      virtualFold=folds.get('chain:'+boundPlan.weight)||await evaluateConvTransform(boundPlan,left.main,decode,method);folds.set('chain:'+boundPlan.weight,virtualFold);
      virtualFold={...virtualFold,comparisonValues:bias?virtualFold.bias:virtualFold.values};basis=bias&&!boundPlan.bias?'derived_zero_conv_bias_after_batchnorm_fold':'graph_bound_conv_affine_chain';
    }
    if(!base&&!explicit.has(name)){
      const byViewName=contexts?.[0].views.get(name.replace(/_quantized$/,''));
      const candidates=transformedMatches?.direct.get(name)||(byViewName?[{view:byViewName,reference_op:byViewName.nodes.at(-1),candidate_op:use?.[0]?.op.index??null,port:use?.[0]?.role??null}]:[]);
      const origins=new Set(candidates.map(x=>x.view.origin));
      if(candidates.length&&origins.size===1&&!reserved.has(candidates[0].view.origin)){
        const v=candidates[0].view;
        if(candidates.every(x=>shapeEqual(x.view.source.shape,v.source.shape))){baseName=v.origin+'::binding:'+name;base=v.source;layout={kind:'constant_layout',source:v.origin,source_shape:left.main.get(v.origin)?.shape||v.source.shape,target_shape:v.source.shape,view_nodes:v.nodes,controls:v.controls,dependencies:v.dependencies||[],expression:v.expression||null,parameter_ports:candidates.map(x=>({reference_op:x.reference_op,candidate_op:x.candidate_op,port:x.port}))};basis='graph_bound_constant_layout';}
      }
    }
    if(!base&&foldBatchNorm){
      const use=usesRight.get(name);
      const matches=use?.length===1&&use[0].role==='bias'&&use[0].op.graph_node_name
        ?[...plans].filter(([,p])=>!p.bias&&p.conv.graph_node_name===normalizedOperatorName(use[0].op)):[];
      if(matches.length===1){
        const [weightName,plan]=matches[0];virtualFold=folds.get(weightName)||await foldedValues(plan,left.main.get(weightName),left.main,method);folds.set(weightName,virtualFold);
        baseName=weightName+'::folded_zero_bias';base={name:baseName,dtype:'FLOAT32',shape:[left.main.get(weightName).shape[0]]};basis='derived_zero_conv_bias_after_batchnorm_fold';
      }
    }
    const row={candidate:name,baseline:baseName||null,shape:source?.shape||null,baseline_dtype:base?.dtype||null,candidate_dtype:source?.dtype||null,parameter_role:usesRight.get(name)?.length===1?usesRight.get(name)[0].role:'other_initializer',matching_basis:basis,transformation:null};
    if(!source||!base||used.has(baseName)&&!layout){
      const unused=source&&contexts&&!contexts[1].consumers.has(name)&&!candidateAnalysis.outputs?.some(t=>t.name===name)&&right.rows.every(r=>r.scope==='main_graph'&&r.role==='graph_initializer')&&!candidateAnalysis.ops.some(o=>o.onnx_model_local_function||o.onnx_attributes?.some(a=>a.has_graph||a.graph_count||['GRAPH','GRAPHS'].includes(a.type)));
      rows.push({...row,status:'unmatched',reason:unused?'unused_serialized_candidate_constant':'no_unambiguous_one_to_one_pair',...(unused?{scope_observation:{kind:'unreferenced_initializer',graph_inputs:0,graph_outputs:0,comparison:'not_compared'}}:{})});continue;}
    if((fp8Method(method)||ggufMethod(method))&&base.dtype===source.dtype&&['FLOAT32','FLOAT16','BFLOAT16'].includes(base.dtype)&&shapeEqual(base.shape,source.shape)){used.add(baseName);rows.push({...row,...await compareStoredScalar({baselineSource,candidateSource,baselineAnalysis,candidateAnalysis,base,source,signal,onProgress})});continue;}
    if(ggufMethod(method)&&!['FLOAT16','FLOAT32','BFLOAT16'].includes(source.dtype)){
      if(!shapeEqual(base.shape,source.shape)){rows.push({...row,status:'unmatched',reason:'tensor_shape_mismatch'});continue;}
      used.add(baseName);rows.push({...row,...await compareGguf({base,source,candidateSource,candidateAnalysis,method,importance,signal,onProgress})});continue;
    }
    if(fp8Method(method)&&source.dtype==='F8_E4M3'){
      if(!shapeEqual(base.shape,source.shape)){rows.push({...row,status:'unmatched',reason:'tensor_shape_mismatch'});continue;}
      used.add(baseName);rows.push({...row,...await compareFp8({base,source,scale:right.main.get(fp8ScaleName(name,method)),candidateSource,candidateAnalysis,method,signal,onProgress})});continue;
    }
    used.add(baseName);if(layout&&left.main.has(layout.source))used.add(layout.source);
    const bu=usesLeft.get(baseName),cu=usesRight.get(name);
    const transpose=base.shape.length===2&&/^FLOAT/.test(base.dtype)&&bu?.length===1&&cu?.length===1&&bu[0].role==='weight'&&cu[0].role==='weight'&&bu[0].op.name==='Gemm'&&attr(bu[0].op,'transB',0)===1&&attr(bu[0].op,'alpha',1)===1&&(['MatMul','QLinearMatMul'].includes(cu[0].op.name)||qgemm(cu[0].op)&&!attr(cu[0].op,'transB',0))&&shapeEqual([...base.shape].reverse(),source.shape);
    if(!transpose&&!shapeEqual(base.shape,source.shape)){rows.push({...row,status:'unmatched',reason:'tensor_shape_mismatch'});continue;}
    if(!virtualFold&&['INT64','UINT64'].includes(base.dtype)&&base.dtype===source.dtype){
      if(!shapeEqual(baseQs.get(baseName)||[],qs.get(name)||[])){rows.push({...row,status:'not_assessed',reason:'quantized_baseline_contract_changed'});continue;}
      const compared=await compareExactIntegerSources(base,source,{method,signal});if(layout){row.transformation=layout;if(compared.compared_value_count)for(const n of [...layout.controls,...layout.dependencies])foldConsumed.add(n);}
      rows.push({...row,...compared});continue;
    }
    if(!virtualFold&&!foldBatchNorm&&base.readWindow&&source.readWindow&&count(base.shape)>1_048_576){
      rows.push({...row,...await compareWindows(base,source,{method,signal,onProgress})});continue;
    }
    let a=virtualFold?((virtualFold.comparisonValues||virtualFold.bias)?{values:virtualFold.comparisonValues||virtualFold.bias}:{reason:virtualFold.reason}):await decode(base),b=await decode(source),fold=null;
    if(layout)row.transformation=layout;
    if(virtualFold)row.transformation=virtualFold.transformation||null;
    if(!virtualFold&&!retainedConv&&plans.has(baseName)){
      fold=await foldedValues(plans.get(baseName),base,left.main,method);folds.set(baseName,fold);
      if(fold.values){a=fold;row.transformation=fold.transformation;fold.transformation.parameters.forEach(n=>foldConsumed.add(n));}
      else a=fold;
    }else if(!virtualFold&&!retainedConv&&foldBatchNorm){
      const entry=[...plans].find(([,p])=>p.bias===baseName);
      if(entry){fold=folds.get(entry[0])||await foldedValues(entry[1],left.main.get(entry[0]),left.main,method);folds.set(entry[0],fold);a=fold.bias?{values:fold.bias}:fold;row.transformation=fold.transformation||null;}
    }
    if(a.reason||b.reason){rows.push({...row,status:'not_assessed',reason:a.reason||b.reason});continue;}
    if(virtualFold?.transformation){for(const n of [...virtualFold.transformation.parameters||[],...virtualFold.transformation.controls||[]])foldConsumed.add(n);}
    if(layout)for(const n of [...layout.controls,...layout.dependencies])foldConsumed.add(n);
    if(transpose){const values=new Float64Array(a.values.length),[height,width]=base.shape;for(let y=0;y<height;y++)for(let x=0;x<width;x++)values[x*height+y]=a.values[y*width+x];a={...a,values};row.transformation={kind:'gemm_transB_to_matmul',baseline_shape:base.shape,candidate_shape:source.shape,permutation:[1,0],source:'ONNX Gemm transB=1 and alpha=1; both initializer parameter ports are uniquely bound'};}
    row.serialized_sources={baseline:base.serialized_scope||'main_graph_initializer',candidate:source.serialized_scope||'main_graph_initializer'};
    row.decoding={baseline:a.decoding||{representation:'explicit_fp32_batchnorm_fold'},candidate:b.decoding||null};
    let q=null,floatFormat=null;
    if(/^(U?INT)/.test(base.dtype)&&base.dtype===source.dtype&&!shapeEqual(baseQs.get(baseName)||[],qs.get(name)||[])){rows.push({...row,status:'not_assessed',reason:'quantized_baseline_contract_changed',quantization:{baseline:baseQs.get(baseName)||[],candidate:qs.get(name)||[]},numerical_similarity:weightSimilarity(a.values,b.values)});continue;}
    if(/^(U?INT)/.test(source.dtype)&&/^FLOAT/.test(base.dtype)){
      q=affine(qs.get(name),source);if(q.reason){rows.push({...row,status:'not_assessed',reason:q.reason,quantization:{candidate:qs.get(name)||[]},numerical_similarity:null,numerical_representation:'incomparable_units_without_affine_contract'});continue;}
    }else if(['FLOAT32','FLOAT64'].includes(base.dtype)&&['FLOAT16','BFLOAT16'].includes(source.dtype)){floatFormat=source.dtype;
    }else if(base.dtype!==source.dtype){rows.push({...row,status:'not_assessed',reason:'conversion_requires_a_separate_numeric_contract',numerical_similarity:weightSimilarity(a.values,b.values),fp16_risk:/^FLOAT/.test(base.dtype)?fp16Risk(a.values):null});continue;}
    const tensorMethod=row.parameter_role==='bias'&&biasMethod?biasMethod:method;
    let compared=compare(a.values,b.values,q,{method:producerMethod(tensorMethod)?'nearest_even_fp32':tensorMethod,folded:!!row.transformation,floatFormat});
    if(q&&producerMethod(method))compared=compareProducerArithmetic(a.values,b.values,q,source.dtype,method,compared);
    if(q&&method==='symmetric_int8_range'&&row.parameter_role==='weight'){
      const serialized=compared;
      compared=compareRange(a.values,b.values,q);
      compared.serialized_scale_observation={half_step_exceeded_count:serialized.half_step_exceeded_count,rounding_mismatch_count:serialized.rounding_mismatch_count,maximum_absolute_error:serialized.maximum_absolute_error,maximum_error_steps:serialized.maximum_error_steps,arithmetic:serialized.affine_arithmetic};
      if(compared.status==='not_assessed')compared={...compared,numerical_similarity:weightSimilarity(a.values,b.values,{reconstruct:(v,i)=>(v-q.zero_points[q.index(i)])*q.scales[q.index(i)]})};
    }
    // Diagnostics evaluate every value under each complete tensor recipe.
    // They never mix arithmetic per element or silently change the selected hypothesis.
    if(q&&source.dtype==='INT8'&&base.dtype==='FLOAT32'&&compared.status==='out_of_bound'){
      compared.arithmetic_diagnostics=['nearest_even','nearest_even_fp32'].map(m=>arithmeticDiagnostic(compare(a.values,b.values,q,{method:m}),m));
      compared.arithmetic_diagnostics.push(arithmeticDiagnostic(compareRange(a.values,b.values,q),'symmetric_int8_range'));
      compared.interpretation='Selected arithmetic hypothesis does not reproduce the codes. Alternative full-tensor recipes are observations, not evidence of tampering or historical derivation.';
    }
    if(!q&&!floatFormat&&compared.numerical_similarity.observed==='changed_values'&&base.shape.length>1)compared.permutation_observations=[...new Set([0,base.shape.length-1])].map(axis=>exactAxisPermutation(a.values,b.values,base.shape,axis));
    rows.push({...row,...compared,quantization:q?{parameterization:q.parameterization,axis:q.axis,scales:q.scales,zero_points:q.zero_points,range:q.range,contract_cautions:q.contract_cautions||[],derivation:q.derivation||null}:null,fp16_risk:base.dtype==='FLOAT32'?fp16Risk(a.values):null});
    onProgress?.({completed:rows.length,total:right.main.size});
  }
  const unmatchedBaseline=[...left.main.keys()].filter(n=>!auxLeft.has(n)&&!used.has(n)&&!foldConsumed.has(n));
  const nested=[...left.rows,...right.rows].filter(r=>r.scope!=='main_graph'||r.role!=='graph_initializer');
  const coverage={candidate_tensors:rows.length,matched:rows.filter(r=>r.status==='match').length,out_of_bound:rows.filter(r=>r.status==='out_of_bound').length,
    unmatched:rows.filter(r=>r.status==='unmatched').length,not_assessed:rows.filter(r=>r.status==='not_assessed').length,
    compared_values:rows.reduce((n,r)=>n+BigInt(r.compared_value_count||0),0n).toString(),unmatched_baseline:unmatchedBaseline,
    excluded_quantization_parameters:{baseline:[...auxLeft].sort(),candidate:[...auxRight].sort()},folded_baseline_parameters:[...foldConsumed].sort(),
    other_tensor_scopes:nested.map(r=>({scope:r.scope,role:r.role,name:r.name}))};
  const complete=BigInt(coverage.compared_values)>0n&&rows.length>0&&!coverage.unmatched&&!coverage.not_assessed&&!unmatchedBaseline.length&&!nested.length;
  const body={schema:WEIGHT_LINEAGE_SCHEMA,method_version:'1.6.0',baseline:{filename:baselineAnalysis.filename||null,sha256:baselineHash},candidate:{filename:candidateAnalysis.filename||null,sha256:candidateHash},
    hypothesis:{method,...(importance?{importance:importance.identity}:{}),...(biasMethod?{bias_method:biasMethod}:{}),fold_batchnorm:foldBatchNorm,mapping,...(lineageProfile(method)?{profile:lineageProfile(method)}:{})},status:coverage.out_of_bound?'mismatch':complete?'consistent':'incomplete',
    coverage, parameter_coverage:Object.fromEntries(['weight','bias','other_initializer'].map(role=>{const selected=rows.filter(r=>r.parameter_role===role);return [role,{total:selected.length,matched:selected.filter(r=>r.status==='match').length,out_of_bound:selected.filter(r=>r.status==='out_of_bound').length,unmatched:selected.filter(r=>r.status==='unmatched').length,not_assessed:selected.filter(r=>r.status==='not_assessed').length}];})), tensors:rows, structural_comparison:structural, weight_regions:weightRegions(rows), historical_derivation:'not_established',model_execution:false,interpretation_boundary:BOUNDARY};
  if(controls)body.control_comparison=compareLineageControls(body,controls);
  if(declaration)body.declaration=bindLineageDeclaration(declaration,body);
  if(importanceSource)await verifySourceAfterRead(importanceSource,importance.identity.sha256,{signal});
  await verifySourceAfterRead(baselineSource,baselineHash,{signal});await verifySourceAfterRead(candidateSource,candidateHash,{signal});
  return {...body,receipt_sha256:sha256TextHex(canonicalJson(body))};
}
export function validateWeightLineage(receipt) {
  if(receipt?.schema!==WEIGHT_LINEAGE_SCHEMA||!['1.0.0','1.0.1','1.1.0','1.2.0','1.2.1','1.3.0','1.4.0','1.5.0','1.6.0'].includes(receipt.method_version)||receipt.interpretation_boundary!==BOUNDARY)throw Error('Unsupported lineage receipt.');
  if(!METHODS.has(receipt.hypothesis?.method))throw Error('Unsupported lineage arithmetic hypothesis.');
  if(lineageProfile(receipt.hypothesis.method)&&canonicalJson(receipt.hypothesis.profile)!==canonicalJson(lineageProfile(receipt.hypothesis.method)))throw Error('Producer profile identity mismatch.');
  if(receipt.hypothesis.bias_method&&(!['nearest_even','nearest_even_fp32'].includes(receipt.hypothesis.bias_method)||!['nearest_even','nearest_even_fp32','symmetric_int8_range'].includes(receipt.hypothesis.method)))throw Error('Unsupported bias arithmetic hypothesis.');
  const {receipt_sha256,...body}=receipt;
  if(!/^[a-f0-9]{64}$/.test(receipt.baseline?.sha256)||!/^[a-f0-9]{64}$/.test(receipt.candidate?.sha256)||sha256TextHex(canonicalJson(body))!==receipt_sha256)throw Error('Lineage receipt digest mismatch.');
  if(!Array.isArray(receipt.tensors)||receipt.coverage?.candidate_tensors!==receipt.tensors.length)throw Error('Lineage receipt coverage mismatch.');
  for(const [status,key] of [['match','matched'],['out_of_bound','out_of_bound'],['unmatched','unmatched'],['not_assessed','not_assessed']])if(receipt.coverage[key]!==receipt.tensors.filter(r=>r.status===status).length)throw Error('Lineage receipt status counts mismatch.');
  if(receipt.tensors.some(r=>!['match','out_of_bound','unmatched','not_assessed'].includes(r.status)))throw Error('Invalid tensor result.');
  const decimal=value=>typeof value==='string'&&/^(0|[1-9][0-9]*)$/.test(value);
  const uniqueNames=value=>Array.isArray(value)&&value.every(n=>typeof n==='string'&&n.length>0)&&new Set(value).size===value.length;
  const coverage=receipt.coverage;
  if(typeof receipt.hypothesis.fold_batchnorm!=='boolean'||!Array.isArray(receipt.hypothesis.mapping))throw Error('Missing lineage computation settings.');
  for(const key of ['unmatched_baseline','folded_baseline_parameters'])if(!uniqueNames(coverage[key]))throw Error('Invalid lineage coverage scope.');
  for(const key of ['baseline','candidate'])if(!uniqueNames(coverage.excluded_quantization_parameters?.[key]))throw Error('Invalid lineage auxiliary scope.');
  if(!Array.isArray(coverage.other_tensor_scopes)||!decimal(coverage.compared_values))throw Error('Invalid lineage value coverage.');
  const names=new Set(),baselineNames=new Set();let compared=0n;
  for(const row of receipt.tensors){
    if(typeof row.candidate!=='string'||!row.candidate||names.has(row.candidate))throw Error('Duplicate lineage candidate.');names.add(row.candidate);
    if(row.compared_value_count!=null){
      if(!Array.isArray(row.shape)||row.shape.some(n=>!Number.isSafeInteger(n)||n<0)||!decimal(row.compared_value_count)||BigInt(row.compared_value_count)!==BigInt(count(row.shape)??-1))throw Error('Lineage compared-value count mismatch.');
      if(typeof row.baseline!=='string'||!row.baseline||typeof row.baseline_dtype!=='string'||typeof row.candidate_dtype!=='string')throw Error('Missing compared tensor identity.');
      if(!decimal(row.nonfinite_count)||(!decimal(row.different_value_count)&&!decimal(row.rounding_mismatch_count)))throw Error('Missing lineage comparison observations.');
      const decisionKeys=['scale_mismatch_count',...(fp32Method(row.parameter_role==='bias'&&receipt.hypothesis.bias_method||receipt.hypothesis.method)&&!row.range_scale_contract?[]:['half_step_exceeded_count']),'different_value_count','rounding_mismatch_count'];
      if(row.status==='out_of_bound'&&!decisionKeys.some(k=>decimal(row[k])&&BigInt(row[k])>0n))throw Error('Contradiction has no differing values.');
      const metrics=row.numerical_similarity;
      if(metrics){
        for(const key of ['value_count','finite_pair_count','nonfinite_pair_count','equal_value_count','signed_zero_difference_count'])if(!/^(0|[1-9][0-9]*)$/.test(metrics[key]||''))throw Error('Invalid full-value metric count.');
        if(metrics.value_count!==row.compared_value_count||BigInt(metrics.finite_pair_count)+BigInt(metrics.nonfinite_pair_count)!==BigInt(metrics.value_count)||BigInt(metrics.equal_value_count)>BigInt(metrics.finite_pair_count)||BigInt(metrics.signed_zero_difference_count)>BigInt(metrics.equal_value_count))throw Error('Full-value metric conservation mismatch.');
        if(metrics.cosine!=null&&(!Number.isFinite(metrics.cosine)||metrics.cosine< -1||metrics.cosine>1||BigInt(metrics.nonfinite_pair_count)>0n))throw Error('Invalid full-value cosine.');
      }
      validateProfileObservation(receipt,row);
      compared+=BigInt(row.compared_value_count);
      if(!row.baseline||baselineNames.has(row.baseline))throw Error('Non-unique compared baseline.');baselineNames.add(row.baseline);
      for(const key of ['scale_mismatch_count','half_step_exceeded_count','different_value_count','rounding_mismatch_count','saturated_reference_count','nonfinite_count'])if(row[key]!=null&&(!/^(0|[1-9][0-9]*)$/.test(row[key])||BigInt(row[key])>BigInt(row.compared_value_count)))throw Error('Invalid lineage metric count.');
      if(row.status==='match'&&[...(fp32Method(row.parameter_role==='bias'&&receipt.hypothesis.bias_method||receipt.hypothesis.method)&&!row.range_scale_contract?[]:['half_step_exceeded_count']),'scale_mismatch_count','different_value_count','rounding_mismatch_count','nonfinite_count'].some(k=>BigInt(row[k]||0)>0n))throw Error('Matched tensor contains contradictory differences.');
    }else if(['match','out_of_bound'].includes(row.status))throw Error('Assessed lineage row has no compared values.');
  }
  if(String(compared)!==receipt.coverage.compared_values)throw Error('Lineage value conservation mismatch.');
  if(receipt.parameter_coverage){for(const role of ['weight','bias','other_initializer']){const rows=receipt.tensors.filter(r=>r.parameter_role===role),expected={total:rows.length,matched:rows.filter(r=>r.status==='match').length,out_of_bound:rows.filter(r=>r.status==='out_of_bound').length,unmatched:rows.filter(r=>r.status==='unmatched').length,not_assessed:rows.filter(r=>r.status==='not_assessed').length};if(!shapeEqual(receipt.parameter_coverage[role],expected))throw Error('Parameter-role coverage mismatch.');}}
  const c=receipt.coverage,complete=BigInt(c.compared_values)>0n&&c.candidate_tensors>0&&!c.unmatched&&!c.not_assessed&&!c.unmatched_baseline.length&&!c.other_tensor_scopes.length;
  if(receipt.status!==(c.out_of_bound?'mismatch':complete?'consistent':'incomplete')||receipt.historical_derivation!=='not_established'||receipt.model_execution!==false)throw Error('Lineage conclusion exceeds its coverage.');
  return receipt;
}

export async function inspectOnnxFp16Risk(source,analysis,{signal}={}) {
  const hash=await hashSource(source,{signal});
  if(analysis?.format!=='onnx'||analysis.model_sha256&&analysis.model_sha256!==hash)throw Error('FP16 risk source identity mismatch.');
  const parsed=sources(await readBytes(source),analysis),rows=[];
  for(const entry of parsed.rows){
    signal?.throwIfAborted();
    if(!['FLOAT32','FLOAT64'].includes(entry.dtype))continue;
    const decoded=await decode(entry);
    rows.push({name:entry.name,scope:entry.scope,role:entry.role,shape:entry.shape,dtype:entry.dtype,
      status:decoded.reason?'not_assessed':'assessed',...(decoded.reason?{reason:decoded.reason}:{...fp16Risk(decoded.values)})});
  }
  await verifySourceAfterRead(source,hash,{signal});
  const body={schema:'deepbom.fp16_conversion_risk.v1',artifact_sha256:hash,tensors:rows,
    coverage:{floating_tensors:rows.length,assessed:rows.filter(r=>r.status==='assessed').length,not_assessed:rows.filter(r=>r.status!=='assessed').length},
    model_execution:false,interpretation_boundary:'Conversion range and rounding risks from complete decoded tensor values, not predicted task accuracy. Unavailable values are not counted as zero risk.'};
  return {...body,receipt_sha256:sha256TextHex(canonicalJson(body))};
}

export function compareLineageControls(receipt,input){
  if(input?.schema!=='deepbom.lineage_controls.v1'||!Array.isArray(input.controls)||input.controls.length>16)throw Error('Expected at most 16 labelled control receipts.');
  const controls=input.controls.map(entry=>{
    if(entry.known_unrelated!==true||typeof entry.label_source!=='string'||!entry.label_source)throw Error('Controls require an explicit unrelated-model label and its source.');
    const r=validateWeightLineage(entry.receipt);
    if(r.baseline.sha256!==receipt.baseline.sha256||r.candidate.sha256===receipt.candidate.sha256||r.hypothesis.method!==receipt.hypothesis.method||(r.hypothesis.bias_method||null)!==(receipt.hypothesis.bias_method||null)||r.hypothesis.fold_batchnorm!==receipt.hypothesis.fold_batchnorm)throw Error('Control reference, hypothesis or candidate identity is incompatible.');
    return {...entry,receipt:r};
  });
  if(new Set(controls.map(c=>c.receipt.candidate.sha256)).size!==controls.length)throw Error('Duplicate control artifact.');
  return {schema:'deepbom.lineage_control_comparison.v1',controls:controls.map(c=>({artifact_sha256:c.receipt.candidate.sha256,receipt_sha256:c.receipt.receipt_sha256,label_source:c.label_source,label_authentication:'caller_asserted'})),tensors:receipt.tensors.map(row=>{
    const cosine=row.numerical_similarity?.cosine;
    const values=controls.flatMap(c=>{const matches=c.receipt.tensors.filter(t=>t.baseline===row.baseline&&shapeEqual(t.shape,row.shape)&&t.baseline_dtype===row.baseline_dtype&&t.candidate_dtype===row.candidate_dtype&&shapeEqual(t.transformation,row.transformation)&&shapeEqual(t.quantization,row.quantization)&&t.compared_value_count===row.compared_value_count&&Number.isFinite(t.numerical_similarity?.cosine));return matches.length===1?[{artifact_sha256:c.receipt.candidate.sha256,cosine:matches[0].numerical_similarity.cosine}]:[];});
    return {baseline:row.baseline,candidate:row.candidate,cosine:cosine??null,control_count:values.length,empirical_rank:Number.isFinite(cosine)&&values.length?values.filter(v=>v.cosine<=cosine).length/values.length:null,controls:values};
  }),boundary:'Descriptive per-tensor ranks from supplied complete-value receipts with the same reference, shapes, dtype and numeric contract. Imported control receipts and unrelated-model labels are not authenticated or re-executed. No ancestry threshold, p-value or training-history verdict.'};
}
