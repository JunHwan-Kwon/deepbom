import {Sha256Accumulator} from './sha256-sync.js';
/** Identify exact coordinate permutations; never declare whole-model invariance. */
export function exactAxisPermutation(a,b,shape,axis=0,{maxValues=1_048_576,maxChannels=8192}={}) {
  if(a.length!==b.length||!Array.isArray(shape)||shape.reduce((n,d)=>n*d,1)!==a.length||axis<0||axis>=shape.length)throw Error('Invalid permutation probe shape.');
  if(a.length>maxValues||shape[axis]>maxChannels)return {status:'not_assessed',reason:'permutation_probe_budget',axis,max_values:maxValues,max_channels:maxChannels};
  if(shape[axis]<2||!a.length)return {status:'not_applicable',axis};
  const stride=shape.slice(axis+1).reduce((n,d)=>n*d,1),channels=shape[axis],outer=a.length/(stride*channels);
  const hashes=values=>Array.from({length:channels},(_,channel)=>{const h=new Sha256Accumulator(),buffer=new Uint8Array(8192),view=new DataView(buffer.buffer);let at=0;for(let o=0;o<outer;o++)for(let j=0;j<stride;j++){const v=values[(o*channels+channel)*stride+j];if(!Number.isFinite(v))return null;view.setFloat64(at,v,true);at+=8;if(at===buffer.length){h.update(buffer);at=0;}}if(at)h.update(buffer.subarray(0,at));return h.digestHex();});
  const left=hashes(a),right=hashes(b);
  if(left.includes(null)||right.includes(null))return {status:'not_assessed',reason:'nonfinite_values',axis};
  if(new Set(left).size!==channels||new Set(right).size!==channels)return {status:'ambiguous',reason:'duplicate_channel_values',axis};
  const indices=new Map(left.map((h,i)=>[h,i])),mapping=right.map(h=>indices.get(h));
  if(mapping.some(i=>i==null))return {status:'no_exact_axis_permutation',axis};
  for(let c=0;c<channels;c++)for(let o=0;o<outer;o++)for(let j=0;j<stride;j++)if(!Object.is(a[(o*channels+mapping[c])*stride+j],b[(o*channels+c)*stride+j]))return {status:'no_exact_axis_permutation',axis};
  return {status:mapping.every((v,i)=>v===i)?'identity':'exact_axis_permutation',axis,candidate_to_baseline_channels:mapping,
    boundary:'Exact tensor-value permutation only. Consistent permutations of graph consumers, residual branches, normalization and outputs are not established; no historical ancestry verdict.'};
}
