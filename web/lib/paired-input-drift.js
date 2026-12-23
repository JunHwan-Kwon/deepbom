import {driftInputPair,inputDriftAvailability,outputDriftObservation,runInputDrift} from './input-drift.js';
import {outputRealValues,outputTop1} from './drift-output.js';

export function bindDriftBatchOne(analysis) {
  const input=analysis?.inputs?.[0];
  const parameter=input?.type_proto?.shapeDimensions?.[0]?.parameter;
  if(analysis?.format!=='onnx'||analysis.inputs?.length!==1||input.shape?.[0]!==-1||!parameter)return analysis;
  const bind=t=>t.shape?.[0]===-1&&t.type_proto?.shapeDimensions?.[0]?.parameter===parameter
    ? {...t,shape:[1,...t.shape.slice(1)],shape_binding:{axis:0,parameter,value:1,source_shape:[...t.shape]}} : t;
  return {...analysis,inputs:analysis.inputs.map(bind),outputs:analysis.outputs?.map(bind)};
}

export function pairedDriftAvailability(reference, deployment) {
  for (const [role,analysis] of [['Reference',reference],['Deployment',deployment]]) {
    const check=inputDriftAvailability(analysis);
    if (!check.ready) return {ready:false,reason:`${role}: ${check.reason}`};
    if (analysis.inputs.length!==1 || analysis.outputs?.length!==1) return {ready:false,reason:'Paired drift requires one input and one output per file. Other interfaces need explicit bindings.'};
  }
  for(const side of ['inputs','outputs']) if(JSON.stringify(reference[side][0].shape)!==JSON.stringify(deployment[side][0].shape)) return {ready:false,reason:'Paired drift requires matching input and output shapes. Layout changes need an explicit binding.'};
  return {ready:true,reason:'Four local runs on the same real-valued input pair. Confirm preprocessing and output order before execution.'};
}

export function sharedDriftInputs(reference, deployment, baselineMode='seeded') {
  const check=pairedDriftAvailability(reference,deployment);if(!check.ready)throw Error(check.reason);
  // Align serialized integer inputs; internal quantizers remain part of execution.
  const anchor=deployment.inputs[0].dtype!=='FLOAT32'?deployment.inputs[0]:reference.inputs[0];
  const pair=driftInputPair(anchor,true,baselineMode);
  const real=Object.fromEntries(['baseline','changed'].map(key=>[key,outputRealValues(pair[key],anchor,anchor.shape).values]));
  const bind=input=>{
    const typed=input.dtype==='FLOAT32'?Float32Array:input.dtype==='INT8'?Int8Array:Uint8Array;
    const bound={};
    for(const key of ['baseline','changed']) {
      bound[key]=typed.from(real[key],v=>input.dtype==='FLOAT32'?v:Math.round(v/input.scale_sample[0]+input.zero_point_sample[0]));
      const restored=outputRealValues(bound[key],input,input.shape).values;
      if(restored.some((v,i)=>Math.fround(v)!==Math.fround(real[key][i]))) throw Error('The input quantization grids cannot represent the same probe. Supply explicitly bound runtime inputs.');
    }
    const n=bound.baseline.length;let touched=0,l2=0;
    for(let i=0;i<n;i++){if(bound.baseline[i]!==bound.changed[i])touched++;l2=Math.hypot(l2,bound.changed[i]-bound.baseline[i]);}
    const realStep=pair.contract.requested_step*(anchor.dtype==='FLOAT32'?1:anchor.scale_sample[0]);
    const quantizers=input.dtype!=='FLOAT32'?[{location:'input boundary',quantization:{status:'complete',scales:input.scale_sample,zero_points:input.zero_point_sample,scale_count:1}}]:input.input_domain_quantizers?.map(q=>({...q,location:`internal ${q.op_name} #${q.op_index}`}))||[];
    const quantization_steps=quantizers.map(q=>{const x=q.quantization,scale=x.status==='complete'&&x.scale_count===1&&x.scales?.length===1&&Number.isFinite(x.scales[0])&&x.scales[0]>0&&x.zero_points?.length===1&&Number.isInteger(x.zero_points[0])?x.scales[0]:null;return {location:q.location,scale,zero_point:scale===null?null:x.zero_points[0],step_to_scale:scale===null?null:realStep/scale,evidence_pointer:q.evidence_pointer??null};});
    return [{...bound,contract:{...pair.contract,name:input.name,dtype:input.dtype,scale:input.scale_sample?.[0]??null,zero_point:input.zero_point_sample?.[0]??null,changed_values:touched,actual_l2:l2,requested_step:realStep,step_unit:'input value',quantization_steps,unit:input.dtype==='FLOAT32'?'input value':'stored input code',binding:'Shared real-valued probe, checked at FLOAT32 precision; code distances may differ.'}}];
  };
  return {reference:bind(reference.inputs[0]),deployment:bind(deployment.inputs[0]),anchor_dtype:anchor.dtype};
}

export async function runPairedInputDrift({reference,deployment,runtime,sha256Hex,signal,onProgress=()=>{},confirmed=false,baselineMode='seeded'}) {
  if(!confirmed) throw Error('Confirm matching preprocessing and output ordering before paired execution.');
  const pairs=sharedDriftInputs(reference.analysis,deployment.analysis,baselineMode);
  const captured={};
  const run=async(role,source)=>runInputDrift({...source,runtime,sha256Hex,signal,inputPairs:pairs[role],onProgress:message=>onProgress(`${role==='reference'?'Reference':'Deployment'}: ${message}`),onOutputs:value=>{captured[role]=value;}});
  const a=await run('reference',reference), b=await run('deployment',deployment);
  const values=(role,source,key)=>{
    const row=captured[role][key][0],tensor=source.analysis.outputs[0];
    if(JSON.stringify(row.shape)!==JSON.stringify(tensor.shape) || row.dtype!==tensor.dtype.toLowerCase())throw Error('Runtime output does not match the bound output contract.');
    const real=outputRealValues(row.data,tensor,row.shape);if(!real)throw Error('Complete output scales are required to compare these outputs in real units.');return real.values;
  };
  const referenceDrift=a.outputs[0].real, deploymentDrift=b.outputs[0].real;
  if(!referenceDrift||!deploymentDrift)throw Error('Output scale binding is incomplete; cross-model drift was not assessed.');
  return {schema:'deepbom.paired_input_drift.v1',generated_at:new Date().toISOString(),reference:a,deployment:b,
    input_binding:{dimension_bindings:{reference:reference.analysis.inputs[0].shape_binding??null,deployment:deployment.analysis.inputs[0].shape_binding??null},confirmation:'User confirmed equal preprocessing, coordinate meaning and output ordering.',precision:'FLOAT32',anchor_dtype:pairs.anchor_dtype},
    baseline_top1:outputTop1(values('reference',reference,'baseline'),values('deployment',deployment,'baseline'),reference.analysis.outputs[0].shape),
    output_difference:{baseline:outputDriftObservation(values('reference',reference,'baseline'),values('deployment',deployment,'baseline')),changed_input:outputDriftObservation(values('reference',reference,'changed'),values('deployment',deployment,'changed'))},
    drift_ratio:referenceDrift.rms>0 && Number.isFinite(deploymentDrift.rms/referenceDrift.rms)?deploymentDrift.rms/referenceDrift.rms:null,
    drift_ratio_status:referenceDrift.rms===0?'zero_reference_drift':Number.isFinite(deploymentDrift.rms/referenceDrift.rms)?'assessed':'outside_numeric_range',
    scope:{executed:['shared_input_binding','per_file_input_drift','cross_model_output_comparison'],not_executed:['accuracy_evaluation','representative_dataset_evaluation']},
    interpretation:'One synthetic probe, not a model-wide sensitivity or accuracy estimate. Code distances may differ after internal quantization and are not observed here.'};
}
