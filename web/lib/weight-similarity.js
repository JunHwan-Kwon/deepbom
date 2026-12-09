// Keep the normalized distance finite when scale/referenceScale overflows
// before multiplication by the norm ratio (the final result may fit).
function relativeDistance(dd,aa,scale,referenceScale) {
  if(!referenceScale||!aa)return null;
  const normRatio=Math.sqrt(dd)/Math.sqrt(aa),scaleRatio=scale/referenceScale;
  return Number.isFinite(scaleRatio)&&scaleRatio!==0?normRatio*scaleRatio:(normRatio*scale)/referenceScale;
}
// Full-value, scale-stable metrics. No ancestry threshold is inferred.
export function weightSimilarity(a,b,{reconstruct=null}={}) {
  if(a.length!==b.length)throw Error('Weight metrics require equal cardinality.');
  let maxA=0,maxB=0,finite=0,nonfinite=0,equal=0,negativeZeroDifferences=0,maxError=0;
  for(let i=0;i<a.length;i++){
    const x=a[i],y=reconstruct?reconstruct(b[i],i):b[i];
    if(!Number.isFinite(x)||!Number.isFinite(y)){nonfinite++;continue;}
    finite++;if(x===y)equal++;if(x===0&&y===0&&!Object.is(x,y))negativeZeroDifferences++;
    maxA=Math.max(maxA,Math.abs(x));maxB=Math.max(maxB,Math.abs(y));maxError=Math.max(maxError,Math.abs(x-y));
  }
  // Compensated accumulation after per-vector scaling avoids square overflow.
  const sums=Array.from({length:4},()=>({sum:0,correction:0}));
  const add=(j,value)=>{const s=sums[j],v=value-s.correction,t=s.sum+v;s.correction=(t-s.sum)-v;s.sum=t;};
  const scale=Number.isFinite(maxError)?maxError:Math.max(maxA,maxB);
  for(let i=0;i<a.length;i++){
    const x=a[i],y=reconstruct?reconstruct(b[i],i):b[i];if(!Number.isFinite(x)||!Number.isFinite(y))continue;
    const u=maxA?x/maxA:0,v=maxB?y/maxB:0,d=scale?(Number.isFinite(x-y)?(x-y)/scale:x/scale-y/scale):0;
    add(0,u*u);add(1,v*v);add(2,u*v);add(3,d*d);
  }
  const [aa,bb,ab,dd]=sums.map(s=>s.sum),cosine=aa&&bb?Math.max(-1,Math.min(1,ab/Math.sqrt(aa)/Math.sqrt(bb))):null;
  const relative=relativeDistance(dd,aa,scale,maxA);
  const rmse=finite?scale*Math.sqrt(dd/finite):null;
  return {method:'deepbom.full_tensor_similarity.v1',scope:'all paired decoded values',value_count:String(a.length),finite_pair_count:String(finite),nonfinite_pair_count:String(nonfinite),
    equal_value_count:String(equal),signed_zero_difference_count:String(negativeZeroDifferences),
    observed:!finite?'not_assessed':nonfinite?'partially_assessed':equal===finite?'equal_values':'changed_values',
    cosine:nonfinite?null:cosine,cosine_unavailable_reason:nonfinite?'nonfinite_pairs':!aa||!bb?'zero_norm':null,
    relative_l2:nonfinite||!Number.isFinite(relative)?null:relative,relative_l2_unavailable_reason:nonfinite?'nonfinite_pairs':!maxA?'zero_reference_norm':!Number.isFinite(relative)?'outside_binary64_range':null,
    rmse:Number.isFinite(rmse)?rmse:null,maximum_absolute_error:finite&&Number.isFinite(maxError)?maxError:null,
    boundary:'Numerical distance is not a training-history decision. Low cosine does not disprove fine-tuning; permutations can change coordinate-wise distance. Zero buffers carry no cosine evidence.'};
}

const view=new DataView(new ArrayBuffer(8));
function roundInteger(n,shift){if(shift<=0)return n<<BigInt(-shift);const divisor=1n<<BigInt(shift),q=n/divisor,r=n%divisor;return q+BigInt(r*2n>divisor||r*2n===divisor&&q%2n===1n);}
/** Round exact binary64 to binary16/bfloat16 without a binary32 double round. */
export function roundFloatingValue(value,format='FLOAT16') {
  if(!['FLOAT16','BFLOAT16'].includes(format))throw Error('Unsupported floating conversion.');
  if(!Number.isFinite(value)||value===0)return value;
  view.setFloat64(0,value,false);const bits=view.getBigUint64(0,false),negative=!!(bits>>63n),exponent=Number((bits>>52n)&2047n);
  const mantissa=(bits&((1n<<52n)-1n))|(exponent?1n<<52n:0n),power=exponent?exponent-1075:-1074;
  const fraction=format==='FLOAT16'?10:7,minExp=format==='FLOAT16'?-14:-126,maxExp=format==='FLOAT16'?15:127;
  const top=mantissa.toString(2).length-1+power,step=Math.max(minExp-fraction,top-fraction),rounded=roundInteger(mantissa,step-power);
  const unsigned=rounded===0n?0:top>maxExp||Number(rounded)*2**step>=2**(maxExp+1)?Infinity:Number(rounded)*2**step;
  return negative?-unsigned:unsigned;
}
export function weightRegions(rows) {
  const regions=[];
  rows.forEach((row,index)=>{
    const observed=row.numerical_similarity?.observed||'not_assessed',last=regions.at(-1);
    if(last&&last.observed===observed&&last.end+1===index){last.end=index;last.tensor_count++;last.candidate_tensors.push(row.candidate);}
    else regions.push({start:index,end:index,tensor_count:1,observed,candidate_tensors:[row.candidate]});
  });
  return {order:'candidate serialized initializer order; not inferred execution order',regions};
}
export function similarityAgainstControls(pair,controls) {
  if(typeof pair?.alignment_contract!=='string'||!pair.alignment_contract)throw Error('Control ranking requires an explicit common alignment contract.');
  const value=pair?.cosine,usable=controls.filter(c=>Number.isFinite(c.metrics?.cosine)&&c.known_unrelated===true&&c.alignment_contract===pair.alignment_contract);
  return {method:'empirical_matched_control_rank.v1',control_count:usable.length,cosine:value??null,
    empirical_rank:value==null||!usable.length?null:usable.filter(c=>c.metrics.cosine<=value).length/usable.length,
    controls:usable.map(c=>({artifact_sha256:c.artifact_sha256,cosine:c.metrics.cosine})),
    boundary:'Descriptive rank in supplied, independently labelled controls; not a p-value or ancestry probability.'};
}

/** Constant-memory metrics for arbitrarily chunked paired values. */
export class StreamingWeightSimilarity {
  constructor(){this.n=0;this.finite=0;this.nonfinite=0;this.equal=0;this.zeroSigns=0;this.a=0;this.b=0;this.scale=0;this.maxError=0;this.sums=[0,0,0,0];this.corrections=[0,0,0,0];}
  add(x,y){
    this.n++;if(!Number.isFinite(x)||!Number.isFinite(y)){this.nonfinite++;return;}
    this.finite++;if(x===y)this.equal++;if(x===0&&y===0&&!Object.is(x,y))this.zeroSigns++;
    const na=Math.max(this.a,Math.abs(x)),nb=Math.max(this.b,Math.abs(y)),error=Math.abs(x-y),ns=Math.max(this.scale,Number.isFinite(error)?error:Math.max(na,nb)),ra=na?this.a/na:1,rb=nb?this.b/nb:1,rs=ns?this.scale/ns:1;
    // Maxima usually stabilize early. Avoid two temporary arrays and four
    // redundant rescalings per value in full-file streaming comparisons.
    if(na!==this.a){this.sums[0]=(this.sums[0]*ra)*ra;this.corrections[0]=(this.corrections[0]*ra)*ra;}
    if(nb!==this.b){this.sums[1]=(this.sums[1]*rb)*rb;this.corrections[1]=(this.corrections[1]*rb)*rb;}
    if(na!==this.a||nb!==this.b){this.sums[2]=(this.sums[2]*ra)*rb;this.corrections[2]=(this.corrections[2]*ra)*rb;}
    if(ns!==this.scale){this.sums[3]=(this.sums[3]*rs)*rs;this.corrections[3]=(this.corrections[3]*rs)*rs;}
    this.a=na;this.b=nb;this.scale=ns;
    const u=na?x/na:0,v=nb?y/nb:0,d=ns?(Number.isFinite(x-y)?(x-y)/ns:x/ns-y/ns):0;
    this.accumulate(0,u*u);this.accumulate(1,v*v);this.accumulate(2,u*v);this.accumulate(3,d*d);
    this.maxError=Math.max(this.maxError,Math.abs(x-y));
  }
  accumulate(i,value){const z=value-this.corrections[i],t=this.sums[i]+z;this.corrections[i]=(t-this.sums[i])-z;this.sums[i]=t;}
  finish(){
    const [aa,bb,ab,dd]=this.sums,relative=relativeDistance(dd,aa,this.scale,this.a),rmse=this.finite?this.scale*Math.sqrt(dd/this.finite):null;
    return {method:'deepbom.full_tensor_similarity.v1',scope:'all paired decoded values; streamed',value_count:String(this.n),finite_pair_count:String(this.finite),nonfinite_pair_count:String(this.nonfinite),equal_value_count:String(this.equal),signed_zero_difference_count:String(this.zeroSigns),
      observed:!this.finite?'not_assessed':this.nonfinite?'partially_assessed':this.equal===this.finite?'equal_values':'changed_values',cosine:this.nonfinite||!aa||!bb?null:Math.max(-1,Math.min(1,ab/Math.sqrt(aa)/Math.sqrt(bb))),cosine_unavailable_reason:this.nonfinite?'nonfinite_pairs':!aa||!bb?'zero_norm':null,
      relative_l2:this.nonfinite||!Number.isFinite(relative)?null:relative,relative_l2_unavailable_reason:this.nonfinite?'nonfinite_pairs':!this.a?'zero_reference_norm':!Number.isFinite(relative)?'outside_binary64_range':null,
      rmse:Number.isFinite(rmse)?rmse:null,maximum_absolute_error:this.finite&&Number.isFinite(this.maxError)?this.maxError:null,boundary:'Complete coordinate-wise numerical observations; no universal ancestry threshold. Permutations and additional training can reduce similarity.'};
  }
}
