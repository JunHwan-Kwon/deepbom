import {lineageProfile} from './lineage-profiles.js';
const even=x=>{const f=Math.floor(x),d=x-f;return d<.5?f:d>.5?f+1:f%2?f+1:f;};

// This mirrors a pinned arithmetic path. It deliberately records invalid casts
// instead of treating their reproducibility as admissible quantization.
export function compareProducerArithmetic(reference,codes,q,dtype,method,observation){
  const profile=lineageProfile(method);
  if(!profile)return {status:'not_assessed',reason:'unknown_producer_profile'};
  const scales=[...q.scales];
  if(dtype==='INT8'){
    if(q.zero_points.some(x=>x!==0))return {status:'not_assessed',reason:'producer_profile_requires_symmetric_int8'};
    const maxima=scales.map(()=>0);
    for(let i=0;i<reference.length;i++){if(!Number.isFinite(reference[i]))return {status:'not_assessed',reason:'nonfinite_reference'};const j=q.index(i);maxima[j]=Math.max(maxima[j],Math.abs(reference[i]));}
    for(let j=0;j<scales.length;j++){scales[j]=maxima[j]>0?maxima[j]*2/profile.quantize_range:1;if(Math.fround(scales[j])!==q.scales[j])return {status:'not_assessed',reason:'producer_scale_does_not_match_serialized_scale'};}
  }else if(dtype!=='INT32')return {...observation,producer_profile:profile};
  let mismatch=0,overflow=0,positive=0,negative=0,saturationMismatch=0,maxClippingError=0,maxClippingSteps=0;
  const witnesses=[];
  for(let i=0;i<reference.length;i++){
    const scale=scales[q.index(i)],x=reference[i],y=codes[i];
    if(!Number.isFinite(x)||!Number.isFinite(y))return {status:'not_assessed',reason:'nonfinite_producer_operand'};
    const rounded=even(dtype==='INT32'?Math.fround(Math.fround(x)/scale):x/scale);
    const outside=!Number.isFinite(rounded)||rounded<q.range[0]||rounded>q.range[1];
    const saturating=Math.min(q.range[1],Math.max(q.range[0],rounded));
    const expected=dtype==='INT32'?(outside?-2147483648:rounded):((rounded+128)%256+256)%256-128;
    if(y!==expected)mismatch++;
    if(outside){
      overflow++;if(rounded>0)positive++;else negative++;
      if(y!==saturating)saturationMismatch++;
      const error=Math.abs(x-y*scale);maxClippingError=Math.max(maxClippingError,error);maxClippingSteps=Math.max(maxClippingSteps,error/scale);
      if(witnesses.length<16)witnesses.push({index:i,reference:x,scale,rounded_before_cast:Number.isFinite(rounded)?rounded:null,stored:y,expected,saturating_code:saturating,reconstruction_error:Number.isFinite(error)?error:null});
    }
  }
  return {...observation,status:mismatch?'out_of_bound':'match',reason:null,
    rounding_mismatch_count:String(mismatch),saturated_reference_count:String(overflow),
    producer_profile:profile,producer_scales:scales,
    numerical_domain:{dtype,assessed_value_count:String(reference.length),precast_out_of_range:String(overflow),positive_exceedances:String(positive),negative_exceedances:String(negative),saturation_contradictions:String(saturationMismatch),
      maximum_clipping_error:Number.isFinite(maxClippingError)?maxClippingError:null,maximum_clipping_error_steps:Number.isFinite(maxClippingSteps)?maxClippingSteps:null,witnesses},
    arithmetic:'Pinned source-matched code reproduction; half-step residual and INT32 admissibility are separate observations'};
}
