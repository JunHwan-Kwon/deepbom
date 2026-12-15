import {payloadReader} from './fp8-lineage.js';
import {scalarDtypeBytes} from './tensor-size.js';
import {Sha256Accumulator} from './sha256-sync.js';
// Compare preserved scalar tensors as their exact encodings. This avoids a
// distribution/cosine pass over unchanged embedding matrices.
export async function compareStoredScalar({baselineSource,candidateSource,baselineAnalysis,candidateAnalysis,base,source,signal,onProgress}){
 if([baselineAnalysis,candidateAnalysis].some(a=>a.gguf&&a.gguf.endianness!=='little'))return {status:'not_assessed',reason:'preserved_scalar_requires_little_endian_payload'};
 const width=['FLOAT32','FLOAT16','BFLOAT16'].includes(base.dtype)?scalarDtypeBytes(base.dtype):null,n=base.shape.reduce((a,b)=>a*b,1);
 const a=baselineAnalysis.tensors.find(t=>t.name===base.name),b=candidateAnalysis.tensors.find(t=>t.name===source.name);
 if(!width||!a||!b||a.byte_length!==b.byte_length||a.byte_length!==n*width)return {status:'not_assessed',reason:'preserved_scalar_payload_contract_invalid'};
 const ar=payloadReader(baselineSource,baselineAnalysis,a),br=payloadReader(candidateSource,candidateAnalysis,b),ah=new Sha256Accumulator(),bh=new Sha256Accumulator();let differences=0,nonfinite=0;
 for(let offset=0;offset<a.byte_length;offset+=1048576){
  signal?.throwIfAborted();const size=Math.min(1048576,a.byte_length-offset),[x,y]=await Promise.all([ar(offset,size),br(offset,size)]),u=new DataView(x.buffer,x.byteOffset,x.byteLength),v=new DataView(y.buffer,y.byteOffset,y.byteLength);
  ah.update(x);bh.update(y);
  const mask=base.dtype==='FLOAT32'?0x7f800000:base.dtype==='FLOAT16'?0x7c00:0x7f80;
  for(let i=0;i<size;i+=width){const l=width===4?u.getUint32(i,true):u.getUint16(i,true),r=width===4?v.getUint32(i,true):v.getUint16(i,true);if(l!==r)differences++;if((l&mask)===mask||(r&mask)===mask)nonfinite++;}
  onProgress?.({phase:'values',tensor:source.name,completed:(offset+size)/width,total:n});
 }
 return {status:nonfinite?'not_assessed':differences?'out_of_bound':'match',reason:nonfinite?'nonfinite_values':null,compared_value_count:String(n),different_value_count:String(differences),nonfinite_count:String(nonfinite),numerical_similarity:null,
  preserved_payload:{baseline_sha256:ah.digestHex(),candidate_sha256:bh.digestHex(),compared_bytes:String(a.byte_length),scalar_encoding:base.dtype},arithmetic:'Unchanged scalar encodings, including signed zero; all paired values inspected'};
}
