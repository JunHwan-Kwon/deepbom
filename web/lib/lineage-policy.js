import {validateWeightLineage} from './weight-lineage.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
import {producerMethod} from './lineage-profiles.js';

const definitions={
  candidate_parameters:{label:'Candidate parameters',reference_complete:false,clipping:'review'},
  no_clipping:{label:'No clipping',reference_complete:false,clipping:'reject'},
  saturation_review:{label:'Saturation review',reference_complete:false,clipping:'saturation_review'},
  full_reference:{label:'Complete reference coverage',reference_complete:true,clipping:'review'},
};
export const LINEAGE_POLICIES=Object.freeze(Object.keys(definitions));
const decimal=x=>typeof x==='string'&&/^(0|[1-9][0-9]*)$/.test(x);
export function lineagePolicy(id){
  if(!Object.hasOwn(definitions,id))throw Error('Unknown lineage acceptance policy.');
  const body={id,version:'1',...definitions[id],require_nonempty:true,require_candidate_complete:true,
    contract:'Validated evidence first; confirmed contradictions precede missing evidence. Code conformance follows the selected procedure. Policies do not establish behavioral safety or historical ancestry.'};
  return {...body,sha256:sha256TextHex(canonicalJson(body))};
}
export function assessLineagePolicy(receipt,id){
  const policy=lineagePolicy(id);validateWeightLineage(receipt);
  const reject=[],hold=[],c=receipt.coverage;
  if(['qat','adaround','fine_tune','distillation','unspecified'].includes(receipt.hypothesis.method))hold.push('conversion_procedure_not_assessable');
  if(BigInt(c.compared_values)===0n||!c.candidate_tensors)hold.push('empty_comparison');
  if(c.out_of_bound)reject.push('stored_values_contradict_selected_procedure');
  if(c.unmatched||c.not_assessed)hold.push('candidate_coverage_incomplete');
  if(c.other_tensor_scopes.length)hold.push('unassessed_tensor_scopes');
  if(policy.reference_complete&&c.unmatched_baseline.length)hold.push('reference_coverage_incomplete');
  let clipped=0n,overflow=0n,saturationContradictions=0n;
  for(const row of receipt.tensors){
    if(!['match','out_of_bound'].includes(row.status))continue;
    if(BigInt(row.nonfinite_count||0))hold.push('nonfinite_values');
    if(row.quantization?.contract_cautions?.length)hold.push('quantization_schema_caution');
    if(row.gguf_contract)hold.push('gguf_numerical_acceptance_bound_not_evaluated');
    if(row.quantization||row.fp8_contract){
      if(!decimal(row.saturated_reference_count))hold.push('clipping_evidence_missing');
      else clipped+=BigInt(row.saturated_reference_count);
    }
    if(producerMethod(receipt.hypothesis.method)&&row.candidate_dtype==='INT32'&&row.quantization){
      const d=row.numerical_domain,keys=['assessed_value_count','precast_out_of_range','positive_exceedances','negative_exceedances','saturation_contradictions'];
      if(!d||d.dtype!=='INT32'||keys.some(k=>!decimal(d[k]))||d.assessed_value_count!==row.compared_value_count||d.precast_out_of_range!==row.saturated_reference_count||BigInt(d.positive_exceedances)+BigInt(d.negative_exceedances)!==BigInt(d.precast_out_of_range)||BigInt(d.saturation_contradictions)>BigInt(d.precast_out_of_range)){
        hold.push('int32_domain_evidence_missing_or_invalid');continue;
      }
      overflow+=BigInt(d.precast_out_of_range);saturationContradictions+=BigInt(d.saturation_contradictions);
    }
  }
  if(clipped>0n){if(policy.clipping==='reject')reject.push('clipping_forbidden');else hold.push('clipping_requires_acceptance_bound');}
  if(policy.clipping==='saturation_review'&&saturationContradictions>0n)reject.push('stored_code_contradicts_saturation');
  const body={schema:'deepbom.lineage_policy_result.v1',receipt_sha256:receipt.receipt_sha256,policy,
    decision:reject.length?'REJECT':hold.length?'HOLD':'ACCEPT',
    reasons:[...new Set([...reject,...hold])],observations:{clipped_values:String(clipped),int32_out_of_range:String(overflow),saturation_contradictions:String(saturationContradictions)},
    interpretation:'Assessment of this bound receipt under the named policy. The receipt must be trusted or independently recomputed; content hashes do not authenticate its issuer.'};
  return {...body,result_sha256:sha256TextHex(canonicalJson(body))};
}
export function validateLineagePolicyResult(receipt,result){
  if(canonicalJson(assessLineagePolicy(receipt,result?.policy?.id))!==canonicalJson(result))throw Error('Lineage policy result does not match the receipt and policy.');
  return result;
}
export function lineageAssessment(receipt,id){return {schema:'deepbom.lineage_assessment.v1',receipt,policy:assessLineagePolicy(receipt,id)};}
