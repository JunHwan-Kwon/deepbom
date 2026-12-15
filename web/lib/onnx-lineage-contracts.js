// Static affine bindings recovered from explicit ONNX graph paths.
// No activation values or calibration data are inferred.
const standard = op => op && ['', 'ai.onnx'].includes(op.domain || '') && op.standard_domain !== false;
const attr = (op,name,fallback) => op.onnx_attributes?.find(a=>a.name===name)?.int_value ?? fallback;
const singleton = shape => Array.isArray(shape) && (shape.length===0 || shape.length===1 && shape[0]===1);
export async function onnxLineageContracts(analysis,sources,decode) {
  const bindings=new Map(),parameterPorts=new Map(),producers=new Map(),consumers=new Map();
  const outputs=new Set((analysis.outputs||[]).map(t=>t.name));
  for(const op of analysis.ops||[]){
    for(const name of op.output_names||[])if(name)producers.set(name,producers.has(name)?null:op);
    for(const [port,name] of (op.input_names||[]).entries())if(name){const rows=consumers.get(name)||[];rows.push({op,port});consumers.set(name,rows);}
  }
  const sole = name => !outputs.has(name) && consumers.get(name)?.length===1 ? consumers.get(name)[0] : null;
  const port = (op,index) => {const set=parameterPorts.get(op)||new Set();set.add(index);parameterPorts.set(op,set);};
  const bind = (name,row) => {const rows=bindings.get(name)||[];rows.push(row);bindings.set(name,rows);};
  async function scalarContract(weight,scaleName,zeroName,derivation,perColumn=false){
    const scale=sources.get(scaleName),zero=zeroName?sources.get(zeroName):null;
    if(!weight||!['INT8','UINT8'].includes(weight.dtype)||scale?.dtype!=='FLOAT32')return null;
    const column=perColumn&&weight.shape.length===2&&scale.shape.length===1&&scale.shape[0]===weight.shape[1]&&scale.shape[0]>1;
    if(!singleton(scale.shape)&&!column)return null;
    if(zeroName&&(!zero||zero.dtype!==weight.dtype||!singleton(zero.shape)&&!(column&&zero.shape.length===1&&zero.shape[0]===weight.shape[1])))return null;
    const s=await decode(scale),z=zero?await decode(zero):{values:[0]};
    if(s.reason||z.reason||s.values.length!==(column?weight.shape[1]:1)||![1,s.values.length].includes(z.values.length))return null;
    // affine() subsequently checks positivity, finiteness and code range.
    return {status:'pass',scale_values:Array.from(s.values),zero_point_values:Array.from(s.values,(_,i)=>z.values[z.values.length===1?0:i]),axis:column?1:null,parameterization:column?'per_axis':'per_tensor',block_size:null,scale_tensor_shape:scale.shape,derivation};
  }
  for(const op of analysis.ops||[]){
    if(!standard(op)||op.name!=='MatMulInteger'||op.output_names.length!==1||!Number.isInteger(op.onnx_imported_opset)||op.onnx_imported_opset<11)continue;
    const weight=sources.get(op.input_names[1]);if(weight?.shape.length!==2)continue;
    const dynamic=producers.get(op.input_names[0]);
    if(!standard(dynamic)||dynamic.name!=='DynamicQuantizeLinear'||dynamic.output_names.length!==3||dynamic.output_names[0]!==op.input_names[0]||dynamic.output_names[2]!==op.input_names[2])continue;
    const castUse=sole(op.output_names[0]),cast=castUse?.op;
    if(!standard(cast)||cast.name!=='Cast'||castUse.port!==0||attr(cast,'to',null)!==1||cast.output_names.length!==1)continue;
    const mulUse=sole(cast.output_names[0]),mul=mulUse?.op;
    if(!standard(mul)||mul.name!=='Mul'||mul.input_names.length!==2)continue;
    const product=producers.get(mul.input_names[1-mulUse.port]);
    if(!standard(product)||product.name!=='Mul'||product.input_names.length!==2)continue;
    const scalePort=product.input_names.indexOf(dynamic.output_names[1]);if(scalePort<0)continue;
    const weightScale=product.input_names[1-scalePort];
    const row=await scalarContract(weight,weightScale,op.input_names[3],{operator:'MatMulInteger',weight_port:1,cast:cast.index,output_scale_mul:mul.index,scale_product:product.index,activation_quantizer:dynamic.index,scale_inputs:[dynamic.output_names[1],weightScale],scale_tensor:weightScale,zero_point_tensor:op.input_names[3]||null,scope:'static weight scale only; activation scale is dynamic',source:'https://onnx.ai/onnx/operators/onnx__MatMulInteger.html'},true);
    if(!row)continue;
    bind(weight.name,row);port(product,1-scalePort);if(op.input_names[3])port(op,3);
  }
  // A per-tensor DQ commutes with Gather. Require every use of the initializer
  // to follow that exact path; per-axis DQ needs a separate axis mapping.
  for(const [name,weight] of sources){
    if(!weight||!['INT8','UINT8'].includes(weight.dtype)||outputs.has(name))continue;
    const uses=consumers.get(name)||[];if(!uses.length||uses.some(u=>!standard(u.op)||u.op.name!=='Gather'||u.port!==0))continue;
    const rows=[];
    for(const {op:gather} of uses){
      const axis=attr(gather,'axis',0);if(!Number.isInteger(axis)||axis < -weight.shape.length||axis>=weight.shape.length||gather.output_names.length!==1)break;
      const dqUse=sole(gather.output_names[0]),dq=dqUse?.op;
      if(!standard(dq)||dq.name!=='DequantizeLinear'||dqUse.port!==0||dq.onnx_imported_opset<10)break;
      const row=await scalarContract(weight,dq.input_names[1],dq.input_names[2],{operator:'Gather -> DequantizeLinear',gather:gather.index,dequantize:dq.index,gather_axis:axis,scale_tensor:dq.input_names[1],zero_point_tensor:dq.input_names[2]||null,scope:'per-tensor embedding scale propagated through an unmodified lookup'});
      if(!row)break;rows.push(row);
    }
    if(rows.length===uses.length)for(const row of rows)bind(name,row);
  }
  return {bindings,parameterPorts};
}

export async function compareExactIntegerSources(base,candidate,{method,signal}={}) {
  const n=base.shape.reduce((n,d)=>n*d,1);
  if(!Number.isSafeInteger(n)||n>100_000_000)return {status:'not_assessed',reason:'tensor_exceeds_explicit_100m_value_limit'};
  const signed=base.dtype==='INT64',values=signed?new BigInt64Array(n):new BigUint64Array(n);
  const valid=v=>typeof v==='bigint'||Number.isSafeInteger(v);
  const normalize=v=>BigInt(v),inRange=v=>signed?BigInt.asIntN(64,v)===v:BigInt.asUintN(64,v)===v;
  let i=0,invalid=false,differences=0,max=0n;const examples=[];
  const a=await base.visit(v=>{if(i>=n||!valid(v)){invalid=true;return;}v=normalize(v);if(!inRange(v))invalid=true;values[i++]=v;});
  if(!a.ok||invalid||i!==n)return {status:'not_assessed',reason:'incomplete_or_inexact_integer_source'};
  i=0;
  const b=await candidate.visit(v=>{if(i%65536===0)signal?.throwIfAborted();if(i>=n||!valid(v)){invalid=true;return;}v=normalize(v);if(!inRange(v))invalid=true;let delta=values[i]-v;if(delta<0n)delta=-delta;
    if(delta){differences++;if(delta>max)max=delta;if(examples.length<16)examples.push({index:i,baseline_decimal:String(values[i]),candidate_decimal:String(v),absolute_error_decimal:String(delta)});}i++;
  });
  if(!b.ok||invalid||i!==n)return {status:'not_assessed',reason:'incomplete_or_inexact_integer_source'};
  const observational=['fine_tune','distillation'].includes(method);
  return {status:observational?'not_assessed':differences?'out_of_bound':'match',reason:observational?'half_step_not_a_valid_derivation_test_for_'+method:null,compared_value_count:String(n),different_value_count:String(differences),half_step_exceeded_count:null,rounding_mismatch_count:null,saturated_reference_count:null,nonfinite_count:'0',maximum_absolute_error:max<=BigInt(Number.MAX_SAFE_INTEGER)?Number(max):null,maximum_absolute_error_decimal:String(max),numerical_similarity:null,arithmetic:'Exact signed/unsigned 64-bit integer equality; no binary64 coercion',examples};
}
