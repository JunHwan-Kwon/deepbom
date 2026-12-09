import {numericSources,readBytes} from './numerical-ir/weight-sources.js';
import {visitSerializedTensorValues} from './tensor-numerical-integrity.js';
import {isArtifactPayloadSource} from './artifact-bundle.js';
import {BoundedFlatBufferReader} from './flatbuffer-reader.js';
const alias=x=>({F32:'FLOAT32',F16:'FLOAT16',F64:'FLOAT64',BF16:'BFLOAT16'}[x]||x);
export async function genericLineageSources(source,analysis) {
  const tensors=analysis.tensors||[];
  const stores=analysis.format==='tflite'?tensors.filter(t=>t.constant_buffer).map(t=>({id:`storage:${t.index}`,name:t.name,dtype:t.dtype,shape:t.shape,
    byte_range:!t.sparse_storage&&Number.isSafeInteger(t.buffer_data_offset)&&Number.isSafeInteger(t.buffer_data_length)?{status:'exact',offset_basis:'artifact_absolute',start:t.buffer_data_offset,end_exclusive:t.buffer_data_offset+t.buffer_data_length}:null})):[];
  const entries=await numericSources(source,analysis,{tensors_and_storage:{storage_objects:stores},artifact:{format:analysis.format,filename:analysis.filename}});
  const rows=entries.map(e=>({...e,dtype:alias(e.dtype),scope:'main_graph',role:'graph_initializer',visit:async visitor=>{
    const result=await e.visit(visitor,{maxValues:100_000_000});
    return {...result,ok:result.status==='assessed'&&(!result.invalid_encoding_count||result.invalid_encoding_count===0),reason:result.reason||result.status};
  }}));
  if(['safetensors','gguf'].includes(analysis.format))for(const row of rows){
    const tensor=tensors.find(t=>t.name===row.name),n=tensor?.shape?.reduce((a,d)=>a*d,1),bytesPerValue=tensor?.byte_length/n;
    if(!tensor||!Number.isSafeInteger(n)||!n||!Number.isFinite(bytesPerValue))continue;
    row.readWindow=async(start,length)=>{
      if(!Number.isSafeInteger(start)||!Number.isSafeInteger(length)||start<0||length<0||start+length>n||!Number.isSafeInteger(start*bytesPerValue)||!Number.isSafeInteger(length*bytesPerValue))throw Error('Unaligned numeric tensor window.');
      const values=new Float64Array(length);let at=0,unsafeInteger=false;
      const input=isArtifactPayloadSource(source)?source.member(tensor.shard_path):source;
      const context=isArtifactPayloadSource(source)?{...analysis,safetensors:{...analysis.safetensors,header_byte_length:tensor.shard_header_byte_length}}:analysis;
      const result=await visitSerializedTensorValues(input,context,{...tensor,shape:[length],data_offset:tensor.data_offset+start*bytesPerValue,byte_length:length*bytesPerValue},v=>{if(at>=length)throw Error('Window decoder exceeded shape.');if(['INT64','UINT64','I64','U64'].includes(row.dtype)&&!Number.isSafeInteger(Number(v)))unsafeInteger=true;values[at++]=Number(v);},{maxValues:length});
      if(unsafeInteger)return {reason:'integer_outside_exact_binary64_range'};
      return result.status==='assessed'&&at===length&&!result.invalid_encoding_count?{values,decoding:result}:{reason:result.reason||'invalid_or_incomplete_window'};
    };
  }
  const main=new Map();for(const r of rows)main.set(r.name,main.has(r.name)?null:r);
  // Only the primary TFLite graph's buffer locations are present in this view.
  if(analysis.format==='tflite'){
    const r=new BoundedFlatBufferReader(await readBytes(source)),root=r.root('TFL3'),graphs=r.vector(root,2,4);
    for(let i=1;i<(graphs?.length||0);i++)rows.push({scope:`subgraph:${i}`,role:'unexpanded_subgraph',name:`subgraph:${i}`});
  }
  return {rows,main};
}
export async function tfliteAffineContracts(source,analysis) {
  if(analysis.format!=='tflite')return new Map();
  const r=new BoundedFlatBufferReader(await readBytes(source)),root=r.root('TFL3'),graphs=r.vector(root,2,4);
  if(!graphs?.length)return new Map();
  const at=graphs.data,g=r.table(at+r.u32(at)),ts=r.vector(g,0,4),out=new Map();
  for(const t of analysis.tensors||[]){
    if(!t.constant_buffer||!ts||t.index>=ts.length)continue;
    const p=ts.data+4*t.index,table=r.table(p+r.u32(p)),q=r.tableField(table,4);if(!q)continue;
    const scales=r.vector(q,2,4),zeros=r.vector(q,3,8);if(!scales?.length||!zeros?.length)continue;
    const sv=Array.from({length:scales.length},(_,i)=>r.f32(scales.data+4*i)),zv=Array.from({length:zeros.length},(_,i)=>Number(r.i64(zeros.data+8*i)));
    out.set(t.name,[{status:'pass',scale_values:sv,zero_point_values:zv,axis:scales.length===1?null:r.scalar(q,6,'i32',0),parameterization:scales.length===1?'per_tensor':'per_axis',block_size:null,scale_tensor_shape:scales.length===1?[]:[scales.length]}]);
  }
  return out;
}
