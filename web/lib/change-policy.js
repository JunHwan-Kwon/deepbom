import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
import {onnxNonWeightFields} from '../onnx.js';
export const CHANGE_POLICY_SCHEMA='deepbom.change_policy.v1';
// Checking a saved result does not rerun its original byte-level observations.
export function validateChangePolicyResult(result) {
  const {result_sha256,...body}=result||{};
  const digest=v=>sha256TextHex(canonicalJson(v));
  const hash=/^[a-f0-9]{64}$/;
  if(Object.keys(body).some(k=>!['schema','policy','policy_sha256','baseline_sha256','candidate_sha256','decision','status','checks','interpretation_boundary'].includes(k))||body.schema!=='deepbom.change_policy_result.v1'||!hash.test(result_sha256||'')||digest(body)!==result_sha256
    ||!hash.test(body.baseline_sha256||'')||!hash.test(body.candidate_sha256||''))throw Error('Invalid change-policy result identity or digest.');
  const policy=validateChangePolicy(body.policy);
  if(digest(policy)!==body.policy_sha256||canonicalJson(policy)!==canonicalJson(body.policy))throw Error('Invalid change-policy binding.');
  if(!Array.isArray(body.checks)||!body.checks.length||body.checks.length>32)throw Error('Invalid change-policy checks.');
  const seen=new Set();
  for(const check of body.checks){
    if(!check||Object.keys(check).some(k=>!['name','status','reason'].includes(k))||!['interfaces','graph','tensor_contracts','non_weight_fields','external_payloads','weight_lineage'].includes(check.name)||typeof check.name!=='string'||seen.has(check.name)||typeof check.reason!=='string'||!['pass','block','pending'].includes(check.status))throw Error('Invalid change-policy check.');
    seen.add(check.name);
  }
  for(const required of ['interfaces','graph','tensor_contracts',...(policy.profile==='weights_only'?['non_weight_fields']:[]),...(policy.require_lineage_consistency?['weight_lineage']:[])])if(!seen.has(required))throw Error('Missing required change-policy check.');
  const decision=body.checks.some(c=>c.status==='block')?'block':body.checks.some(c=>c.status==='pending')?'pending':'pass';
  if(body.decision!==decision||body.status!==(policy.mode==='observe'?'observe':decision)||typeof body.interpretation_boundary!=='string')throw Error('Inconsistent change-policy decision.');
  return result;
}
export function validateChangePolicy(policy) {
  if(!policy||policy.schema!==CHANGE_POLICY_SCHEMA||Object.keys(policy).some(k=>!['schema','profile','mode','require_lineage_consistency'].includes(k))
    ||!['weights_only','preserve_interface_and_structure'].includes(policy.profile)
    ||!['observe','enforce'].includes(policy.mode)
    ||policy.require_lineage_consistency!==undefined&&typeof policy.require_lineage_consistency!=='boolean')throw Error('Invalid change policy.');
  return {...policy,require_lineage_consistency:policy.require_lineage_consistency??false};
}
export function evaluateChangePolicy(diff,policyInput,{baselineBytes,candidateBytes,baselineAnalysis,candidateAnalysis}={}) {
  const policy=validateChangePolicy(policyInput),checks=[],g=diff.graph_delta;
  const check=(name,status,reason)=>checks.push({name,status,reason});
  check('interfaces',g?.interface_comparison_status!=='assessed_serialized_contracts'?'pending':g.input_contract_changed||g.output_contract_changed?'block':'pass','Exact serialized input/output contract comparison.');
  check('graph',g?.executable_graph_status?.baseline!=='serialized_artifact_graph'||g?.executable_graph_status?.candidate!=='serialized_artifact_graph'?'pending':g.topology_changed||g.operator_attributes_changed?'block':'pass','Operator topology, attributes, domains and versions.');
  if(baselineAnalysis?.tensors&&candidateAnalysis?.tensors){
    const contracts=a=>a.tensors.map(t=>({name:t.name,dtype:t.dtype,shape:t.shape,value_kind:t.value_kind||'tensor'})).sort((a,b)=>a.name.localeCompare(b.name));
    check('tensor_contracts',canonicalJson(contracts(baselineAnalysis))===canonicalJson(contracts(candidateAnalysis))?'pass':'block','All named tensor shapes and dtypes, including internal tensors.');
  }else check('tensor_contracts','pending','Complete tensor contracts are unavailable.');
  if(policy.profile==='weights_only'){
    if(diff.format!=='onnx'||!baselineBytes||!candidateBytes)check('non_weight_fields','pending','The exhaustive non-weight protobuf comparison is currently available for embedded ONNX files.');
    else{
      const names=analysis=>{
        const tensors=new Map(analysis.tensors.map(t=>[t.name,t])),result=new Set();
        for(const op of analysis.ops){
          if(!['','ai.onnx'].includes(op.domain))continue;
          const slots={Conv:[1,2],ConvTranspose:[1,2],Gemm:[1,2],MatMul:[1],BatchNormalization:[1,2,3,4],LayerNormalization:[1,2],InstanceNormalization:[1,2]}[op.name]||[];
          for(const i of slots){const t=tensors.get(op.input_names[i]);if(t?.constant_buffer&&['FLOAT32','FLOAT16','BFLOAT16','FLOAT64'].includes(t.dtype))result.add(t.name);}
        }
        return [...result].sort();
      };
      const a=names(baselineAnalysis),b=names(candidateAnalysis);
      const same=canonicalJson(a)===canonicalJson(b)&&canonicalJson(onnxNonWeightFields(baselineBytes,a))===canonicalJson(onnxNonWeightFields(candidateBytes,b));
      check('non_weight_fields',same?'pass':'block','Only numeric payload fields of the same recognized floating parameter initializers may change; all other protobuf fields remain bound, including unknown fields and metadata.');
      if(baselineAnalysis.onnx_external_data?.tensors?.length||candidateAnalysis.onnx_external_data?.tensors?.length)check('external_payloads','pending','External payload changes require a closed artifact-set comparison.');
    }
  }
  if(policy.require_lineage_consistency)check('weight_lineage',diff.weight_lineage?.status==='consistent'?'pass':diff.weight_lineage?.status==='mismatch'?'block':'pending','All tensor pairs must satisfy the recorded numerical conversion hypothesis.');
  const decision=checks.some(c=>c.status==='block')?'block':checks.some(c=>c.status==='pending')?'pending':'pass';
  const body={schema:'deepbom.change_policy_result.v1',policy,policy_sha256:sha256TextHex(canonicalJson(policy)),baseline_sha256:diff.baseline.sha256,candidate_sha256:diff.candidate.sha256,
    decision,status:policy.mode==='observe'?'observe':decision,checks,interpretation_boundary:'A static allowed-change check, not PCCP approval or evidence of task accuracy, safety or clinical validity.'};
  return {...body,result_sha256:sha256TextHex(canonicalJson(body))};
}
