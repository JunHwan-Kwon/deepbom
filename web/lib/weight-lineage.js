import { onnxNumericTensorSources } from '../onnx.js';
import { canonicalJson } from './report-utils.js';
import { sha256TextHex } from './sha256-sync.js';
import { hashSource, readBytes, verifySourceAfterRead } from './numerical-ir/weight-sources.js';

export const WEIGHT_LINEAGE_SCHEMA = 'deepbom.weight_lineage.v1';
const METHODS = new Set(['nearest_even', 'qat', 'adaround', 'unspecified']);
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
function sources(bytes) {
  const rows = onnxNumericTensorSources(bytes);
  return { rows, main: uniqueMap(rows.filter(r => r.scope === 'main_graph' && r.role === 'graph_initializer'), r => r.name) };
}
function decode(source) {
  if (!source) return {reason:'missing_or_ambiguous_initializer'};
  const n = count(source.shape);
  if (n == null || n > 100_000_000) return {reason:'tensor_exceeds_explicit_100m_value_limit'};
  if (!['FLOAT32','FLOAT16','BFLOAT16','FLOAT64','INT8','UINT8','INT16','UINT16','INT32'].includes(source.dtype)) return {reason:'numeric_encoding_not_supported'};
  const values = new Float64Array(n); let i = 0, nonfinite = 0;
  const result = source.visit(v => {
    if (i >= n) throw Error('Initializer decoder exceeded shape cardinality.');
    values[i++] = Number(v); if (!Number.isFinite(Number(v))) nonfinite++;
  });
  if (!result.ok || i !== n) return {reason:result.reason || 'incomplete_initializer_values'};
  return {values,nonfinite};
}
function auxiliary(analysis) {
  const names = new Set();
  for (const b of analysis.onnx_quantization_binding?.bindings || []) {
    if (b.scale_tensor_name) names.add(b.scale_tensor_name);
    if (b.zero_point_tensor_name) names.add(b.zero_point_tensor_name);
  }
  // Preserve explicit graph references even when binding validation failed.
  for (const op of analysis.ops || []) if (standard(op)) {
    if (['QuantizeLinear','DequantizeLinear'].includes(op.name)) op.input_names.slice(1,3).forEach(n => n && names.add(n));
    if (['QLinearConv','QLinearMatMul'].includes(op.name)) [1,2,4,5,6,7].forEach(i => op.input_names[i] && names.add(op.input_names[i]));
  }
  // An initializer is auxiliary only when every use is a quantization
  // parameter. Shared bias/weight/activation uses must be compared normally.
  for (const op of analysis.ops || []) for (const [index,name] of (op.input_names || []).entries()) {
    const parameterSlots=standard(op)?({QuantizeLinear:[1,2],DequantizeLinear:[1,2],QLinearConv:[1,2,4,5,6,7],QLinearMatMul:[1,2,4,5,6,7]}[op.name] || []):[];
    if(!parameterSlots.includes(index))names.delete(name);
  }
  for(const output of analysis.outputs || [])names.delete(output.name);
  return names;
}
function weightUses(analysis) {
  const producers = uniqueMap(analysis.ops || [], op => op.output_names?.length === 1 ? op.output_names[0] : '\0' + op.index);
  const result = new Map();
  for (const op of analysis.ops || []) {
    if (!standard(op)) continue;
    const slots = {Conv:[1,2], ConvTranspose:[1,2], Gemm:[1,2], MatMul:[1], QLinearConv:[3,8], QLinearMatMul:[3], MatMulInteger:[1]}[op.name] || [];
    for (const [position,slot] of slots.entries()) {
      let name = op.input_names[slot]; if (!name) continue;
      const dq = producers.get(name);
      if (dq?.name === 'DequantizeLinear' && standard(dq)) name = dq.input_names[0];
      const use = {op, role:position === 0 ? 'weight' : 'bias'};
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
function affine(rows, source) {
  if (!rows?.length || rows.some(r => r.status !== 'pass')) return {reason:'missing_or_invalid_affine_contract'};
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
  return {...c,range,index:i => c.scales.length === 1 ? 0 : Math.floor(i/stride) % c.scales.length};
}
function nearestEven(x) { const f = Math.floor(x), d = x-f; return d < .5 ? f : d > .5 ? f+1 : f%2 === 0 ? f : f+1; }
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
function compare(a,b,q,{method,folded=false}={}) {
  let exceeded=0, rounding=0, saturated=0, nonfinite=0, maxError=0, maxSteps=0;
  const examples=[];
  for(let i=0;i<a.length;i++){
    const x=a[i], y=b[i];if(!Number.isFinite(x)||!Number.isFinite(y)){nonfinite++;continue;}
    let reconstructed=y, limit=0, expected=x, scale=null, zeroPoint=null;
    if(q){
      const j=q.index(i);scale=q.scales[j];zeroPoint=q.zero_points[j];
      reconstructed=(y-zeroPoint)*scale;limit=scale/2;
      const quotient=x/scale, tentative=nearestEven(quotient);
      const nearTie=Math.abs(Math.abs(quotient-Math.trunc(quotient))-.5)<=8*Number.EPSILON*Math.max(1,Math.abs(quotient));
      expected=(nearTie?exactNearest(x,scale,zeroPoint):tentative+zeroPoint);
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
    if(over)exceeded++;
    if((over||q&&y!==expected)&&examples.length<16)examples.push({index:i,baseline:x,candidate:y,reconstructed,scale,zero_point:zeroPoint,absolute_error:error,half_step:limit,expected_quantized:q?expected:null});
  }
  const hypothesis=q && method!=='nearest_even'?'not_assessed':nonfinite?'not_assessed':exceeded||rounding?'out_of_bound':'match';
  return {status:hypothesis,reason:q&&method!=='nearest_even'?'half_step_not_a_valid_derivation_test_for_'+method:nonfinite?'nonfinite_values':null,
    compared_value_count:String(a.length),half_step_exceeded_count:q?String(exceeded):null,
    different_value_count:q?null:String(exceeded),rounding_mismatch_count:q?String(rounding):null,
    saturated_reference_count:q?String(saturated):null,nonfinite_count:String(nonfinite),
    maximum_absolute_error:Number.isFinite(maxError)?maxError:null,maximum_error_steps:q&&Number.isFinite(maxSteps)?maxSteps:null,
    arithmetic:folded?'FP32 rounded Conv-BatchNorm fold, then exact binary-rational half-step decision':'Serialized numeric values; exact binary-rational half-step and ties-to-even boundary decisions',
    examples};
}
function foldPlan(analysis, sourceMap) {
  const plans=new Map(), uses=weightUses(analysis), consumers=new Map();
  for(const op of analysis.ops||[])for(const n of op.input_names||[]){if(!consumers.has(n))consumers.set(n,[]);consumers.get(n).push(op);}
  for(const [name,bindings] of uses) {
    if(bindings.length!==1||bindings[0].role!=='weight'||bindings[0].op.name!=='Conv')continue;
    const conv=bindings[0].op, next=consumers.get(conv.output_names[0])||[];
    if(next.length!==1||next[0].name!=='BatchNormalization'||!standard(next[0]))continue;
    const bn=next[0];
    if(attr(bn,'training_mode',0)!==0||bn.output_names.filter(Boolean).length!==1||analysis.outputs?.some(t=>t.name===conv.output_names[0]))continue;
    const parameters=bn.input_names.slice(1,5).map(n=>sourceMap.get(n));
    if(parameters.some(p=>!p)||parameters.some(p=>p.dtype!=='FLOAT32'))continue;
    plans.set(name,{conv,bn,parameters,epsilon:attr(bn,'epsilon',1e-5),bias:conv.input_names[2]||null});
  }
  return plans;
}
function foldedValues(plan, source, sourceMap) {
  const w=decode(source), params=plan.parameters.map(decode), bias=plan.bias?decode(sourceMap.get(plan.bias)):null;
  if(w.reason||params.some(p=>p.reason||p.nonfinite)||bias?.reason||bias?.nonfinite)return {reason:'incomplete_batchnorm_fold_values'};
  const channels=source.shape[0], perChannel=w.values.length/channels;
  if(!channels||!Number.isSafeInteger(perChannel)||params.some(p=>p.values.length!==channels)||bias&&bias.values.length!==channels||!Number.isFinite(plan.epsilon)||plan.epsilon<0)return {reason:'invalid_batchnorm_fold_contract'};
  const output=new Float64Array(w.values.length), outBias=new Float64Array(channels);
  for(let c=0;c<channels;c++){
    const [gamma,beta,mean,variance]=params.map(p=>p.values[c]);
    if(variance+plan.epsilon<=0)return {reason:'invalid_batchnorm_variance'};
    // This is a stated, reproducible folding convention; another tool's
    // intermediate rounding is not silently accepted as the same convention.
    const factor=Math.fround(gamma/Math.sqrt(variance+plan.epsilon));
    for(let j=0;j<perChannel;j++)output[c*perChannel+j]=Math.fround(w.values[c*perChannel+j]*factor);
    outBias[c]=Math.fround(Math.fround((bias?bias.values[c]:0)-mean)*factor+beta);
  }
  return {values:output,bias:outBias,transformation:{kind:'conv_batchnorm_fold',conv:plan.conv.graph_node_name||plan.conv.index,batchnorm:plan.bn.graph_node_name||plan.bn.index,epsilon:plan.epsilon,parameters:plan.parameters.map(p=>p.name),rounding:'factor and final weights/bias rounded to FP32'}};
}
export async function verifyWeightLineage({baselineSource,candidateSource,baselineAnalysis,candidateAnalysis,
  method='nearest_even',mapping=[],foldBatchNorm=false,signal,onProgress}={}) {
  if(!METHODS.has(method))throw Error('Unknown lineage quantization method.');
  if(baselineAnalysis?.format!=='onnx'||candidateAnalysis?.format!=='onnx')throw Error('Weight lineage v1 requires two ONNX artifacts.');
  if(!Array.isArray(mapping))throw Error('Lineage mapping must be an array.');
  const [baselineHash,candidateHash]=await Promise.all([hashSource(baselineSource,{signal}),hashSource(candidateSource,{signal})]);
  for(const [analysis,hash] of [[baselineAnalysis,baselineHash],[candidateAnalysis,candidateHash]])if(analysis.model_sha256&&analysis.model_sha256!==hash)throw Error('Lineage artifact identity mismatch.');
  const left=sources(await readBytes(baselineSource)),right=sources(await readBytes(candidateSource));
  const auxLeft=auxiliary(baselineAnalysis),auxRight=auxiliary(candidateAnalysis);
  const usesLeft=weightUses(baselineAnalysis),usesRight=weightUses(candidateAnalysis),qs=contracts(candidateAnalysis),baseQs=contracts(baselineAnalysis);
  const explicit=new Map(),reserved=new Set();
  for(const m of mapping){
    if(!m||Object.keys(m).some(k=>!['baseline','candidate'].includes(k))||!left.main.get(m.baseline)||!right.main.get(m.candidate)||explicit.has(m.candidate)||reserved.has(m.baseline))throw Error('Invalid, duplicate or ambiguous lineage mapping.');
    explicit.set(m.candidate,m.baseline);reserved.add(m.baseline);
  }
  const plans=foldBatchNorm?foldPlan(baselineAnalysis,left.main):new Map(), used=new Set(),rows=[],folds=new Map(),foldConsumed=new Set();
  for(const [name,source] of right.main) {
    signal?.throwIfAborted();if(auxRight.has(name))continue;
    let baseName=explicit.get(name), basis='explicit_tensor_mapping';
    if(!baseName){
      const candidates=[name,name.replace(/_quantized$/,'')].filter((n,i,all)=>all.indexOf(n)===i&&left.main.get(n)&&!reserved.has(n));
      if(candidates.length===1){baseName=candidates[0];basis=baseName===name?'unique_exact_tensor_name':'unique_quantized_name_convention';}
      else if(!candidates.length){
        const use=usesRight.get(name);
        if(use?.length===1&&use[0].op.graph_node_name){
          const matches=[...usesLeft].filter(([n,u])=>!reserved.has(n)&&u.length===1&&u[0].role===use[0].role&&u[0].op.graph_node_name===use[0].op.graph_node_name);
          if(matches.length===1){baseName=matches[0][0];basis='unique_operator_name_and_parameter_port';}
        }
      }
    }
    let base=left.main.get(baseName), virtualFold=null;
    if(!base&&foldBatchNorm){
      const use=usesRight.get(name);
      const matches=use?.length===1&&use[0].role==='bias'&&use[0].op.graph_node_name
        ?[...plans].filter(([,p])=>!p.bias&&p.conv.graph_node_name===use[0].op.graph_node_name):[];
      if(matches.length===1){
        const [weightName,plan]=matches[0];virtualFold=folds.get(weightName)||foldedValues(plan,left.main.get(weightName),left.main);folds.set(weightName,virtualFold);
        baseName=weightName+'::folded_zero_bias';base={name:baseName,dtype:'FLOAT32',shape:[left.main.get(weightName).shape[0]]};basis='derived_zero_conv_bias_after_batchnorm_fold';
      }
    }
    const row={candidate:name,baseline:baseName||null,shape:source?.shape||null,baseline_dtype:base?.dtype||null,candidate_dtype:source?.dtype||null,matching_basis:basis,transformation:null};
    if(!source||!base||used.has(baseName)){rows.push({...row,status:'unmatched',reason:'no_unambiguous_one_to_one_pair'});continue;}
    used.add(baseName);
    if(!shapeEqual(base.shape,source.shape)){rows.push({...row,status:'unmatched',reason:'tensor_shape_mismatch'});continue;}
    let a=virtualFold?(virtualFold.bias?{values:virtualFold.bias}:{reason:virtualFold.reason}):decode(base),b=decode(source),fold=null;
    if(virtualFold)row.transformation=virtualFold.transformation||null;
    if(!virtualFold&&plans.has(baseName)){
      fold=foldedValues(plans.get(baseName),base,left.main);folds.set(baseName,fold);
      if(fold.values){a=fold;row.transformation=fold.transformation;fold.transformation.parameters.forEach(n=>foldConsumed.add(n));}
      else a=fold;
    }else if(!virtualFold&&foldBatchNorm){
      const entry=[...plans].find(([,p])=>p.bias===baseName);
      if(entry){fold=folds.get(entry[0])||foldedValues(entry[1],left.main.get(entry[0]),left.main);folds.set(entry[0],fold);a=fold.bias?{values:fold.bias}:fold;row.transformation=fold.transformation||null;}
    }
    if(a.reason||b.reason){rows.push({...row,status:'not_assessed',reason:a.reason||b.reason});continue;}
    let q=null;
    if(/^(U?INT)/.test(base.dtype)&&base.dtype===source.dtype&&!shapeEqual(baseQs.get(baseName)||[],qs.get(name)||[])){rows.push({...row,status:'not_assessed',reason:'quantized_baseline_contract_changed'});continue;}
    if(/^(U?INT)/.test(source.dtype)&&/^FLOAT/.test(base.dtype)){
      q=affine(qs.get(name),source);if(q.reason){rows.push({...row,status:'not_assessed',reason:q.reason});continue;}
    }else if(base.dtype!==source.dtype){rows.push({...row,status:'not_assessed',reason:'conversion_requires_a_separate_numeric_contract',fp16_risk:/^FLOAT/.test(base.dtype)?fp16Risk(a.values):null});continue;}
    rows.push({...row,...compare(a.values,b.values,q,{method,folded:!!row.transformation}),quantization:q?{parameterization:q.parameterization,axis:q.axis,scales:q.scales,zero_points:q.zero_points,range:q.range}:null,fp16_risk:base.dtype==='FLOAT32'?fp16Risk(a.values):null});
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
  const body={schema:WEIGHT_LINEAGE_SCHEMA,method_version:'1.0.1',baseline:{filename:baselineAnalysis.filename||null,sha256:baselineHash},candidate:{filename:candidateAnalysis.filename||null,sha256:candidateHash},
    hypothesis:{method,fold_batchnorm:foldBatchNorm,mapping},status:coverage.out_of_bound?'mismatch':complete?'consistent':'incomplete',
    coverage, tensors:rows, historical_derivation:'not_established',model_execution:false,interpretation_boundary:BOUNDARY};
  await verifySourceAfterRead(baselineSource,baselineHash,{signal});await verifySourceAfterRead(candidateSource,candidateHash,{signal});
  return {...body,receipt_sha256:sha256TextHex(canonicalJson(body))};
}
export function validateWeightLineage(receipt) {
  if(receipt?.schema!==WEIGHT_LINEAGE_SCHEMA||!['1.0.0','1.0.1'].includes(receipt.method_version)||receipt.interpretation_boundary!==BOUNDARY)throw Error('Unsupported lineage receipt.');
  const {receipt_sha256,...body}=receipt;
  if(!/^[a-f0-9]{64}$/.test(receipt.baseline?.sha256)||!/^[a-f0-9]{64}$/.test(receipt.candidate?.sha256)||sha256TextHex(canonicalJson(body))!==receipt_sha256)throw Error('Lineage receipt digest mismatch.');
  if(!Array.isArray(receipt.tensors)||receipt.coverage?.candidate_tensors!==receipt.tensors.length)throw Error('Lineage receipt coverage mismatch.');
  for(const [status,key] of [['match','matched'],['out_of_bound','out_of_bound'],['unmatched','unmatched'],['not_assessed','not_assessed']])if(receipt.coverage[key]!==receipt.tensors.filter(r=>r.status===status).length)throw Error('Lineage receipt status counts mismatch.');
  if(receipt.tensors.some(r=>!['match','out_of_bound','unmatched','not_assessed'].includes(r.status)))throw Error('Invalid tensor result.');
  const names=new Set(),baselineNames=new Set();let compared=0n;
  for(const row of receipt.tensors){
    if(typeof row.candidate!=='string'||names.has(row.candidate))throw Error('Duplicate lineage candidate.');names.add(row.candidate);
    if(row.compared_value_count!=null){
      if(!/^(0|[1-9][0-9]*)$/.test(row.compared_value_count)||BigInt(row.compared_value_count)!==BigInt(count(row.shape)??-1))throw Error('Lineage compared-value count mismatch.');
      compared+=BigInt(row.compared_value_count);
      if(!row.baseline||baselineNames.has(row.baseline))throw Error('Non-unique compared baseline.');baselineNames.add(row.baseline);
      for(const key of ['half_step_exceeded_count','different_value_count','rounding_mismatch_count','saturated_reference_count','nonfinite_count'])if(row[key]!=null&&(!/^(0|[1-9][0-9]*)$/.test(row[key])||BigInt(row[key])>BigInt(row.compared_value_count)))throw Error('Invalid lineage metric count.');
      if(row.status==='match'&&['half_step_exceeded_count','different_value_count','rounding_mismatch_count','nonfinite_count'].some(k=>BigInt(row[k]||0)>0n))throw Error('Matched tensor contains contradictory differences.');
    }else if(['match','out_of_bound'].includes(row.status))throw Error('Assessed lineage row has no compared values.');
  }
  if(String(compared)!==receipt.coverage.compared_values)throw Error('Lineage value conservation mismatch.');
  const c=receipt.coverage,complete=BigInt(c.compared_values)>0n&&c.candidate_tensors>0&&!c.unmatched&&!c.not_assessed&&!c.unmatched_baseline.length&&!c.other_tensor_scopes.length;
  if(receipt.status!==(c.out_of_bound?'mismatch':complete?'consistent':'incomplete')||receipt.historical_derivation!=='not_established'||receipt.model_execution!==false)throw Error('Lineage conclusion exceeds its coverage.');
  return receipt;
}

export async function inspectOnnxFp16Risk(source,analysis,{signal}={}) {
  const hash=await hashSource(source,{signal});
  if(analysis?.format!=='onnx'||analysis.model_sha256&&analysis.model_sha256!==hash)throw Error('FP16 risk source identity mismatch.');
  const parsed=sources(await readBytes(source)),rows=[];
  for(const entry of parsed.rows){
    signal?.throwIfAborted();
    if(!['FLOAT32','FLOAT64'].includes(entry.dtype))continue;
    const decoded=decode(entry);
    rows.push({name:entry.name,scope:entry.scope,role:entry.role,shape:entry.shape,dtype:entry.dtype,
      status:decoded.reason?'not_assessed':'assessed',...(decoded.reason?{reason:decoded.reason}:{...fp16Risk(decoded.values)})});
  }
  await verifySourceAfterRead(source,hash,{signal});
  const body={schema:'deepbom.fp16_conversion_risk.v1',artifact_sha256:hash,tensors:rows,
    coverage:{floating_tensors:rows.length,assessed:rows.filter(r=>r.status==='assessed').length,not_assessed:rows.filter(r=>r.status!=='assessed').length},
    model_execution:false,interpretation_boundary:'Conversion range and rounding risks from complete decoded tensor values, not predicted task accuracy. Unavailable values are not counted as zero risk.'};
  return {...body,receipt_sha256:sha256TextHex(canonicalJson(body))};
}
