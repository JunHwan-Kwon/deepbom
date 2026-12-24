// Derive navigation evidence from pinned profiles. No model execution or downloads.
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gunzipSync,gzipSync} from 'node:zlib';
import {graphObservations} from '../web/lib/search-graph-observations.js';
const root=new URL('../web/search/data/',import.meta.url),check=process.argv.includes('--check');
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
const catalog=JSON.parse(await readFile(new URL('catalog.json',root)));
async function pinned(descriptor){const bytes=await readFile(new URL(descriptor.file,root));assert.equal(digest(bytes),descriptor.sha256);const raw=gunzipSync(bytes);assert.equal(digest(raw),descriptor.decoded_sha256);return JSON.parse(raw);}
const evidenceRoot=new URL('../web/search/atlas/',import.meta.url);
const index=await pinned(catalog.index),features=new Map(),profiles=[];
function add(type,label,basis,unit,description,model,location,detail){
 const id=type+':'+label;
 if(!features.has(id))features.set(id,{id,type,label,basis,unit,description,members:new Map()});
 const f=features.get(id);if(!f.members.has(model))f.members.set(model,{id:model,locations:new Map()});
 f.members.get(model).locations.set(location,detail);
}
const tensorRules=[
 ['Query projection names',/(?:q_proj|attn_q|attention\.query)\.weight$/],
 ['Key projection names',/(?:k_proj|attn_k|attention\.key)\.weight$/],
 ['Value projection names',/(?:v_proj|attn_v|attention\.value)\.weight$/],
 ['Combined QKV projection names',/(?:qkv|in_proj_qkv|query_key_value|c_attn)\.weight$/],
 ['Feed-forward gate names',/(?:gate_proj|ffn_gate)\.weight$/],
 ['Feed-forward expansion names',/(?:up_proj|ffn_up|fc1)\.weight$/],
 ['Feed-forward contraction names',/(?:down_proj|ffn_down|fc2)\.weight$/],
 ['Expert-bank tensor names',/(?:^|\.)(?:experts\.\d+|ffn_\w+_exps)(?:\.|$)/],
 ['Router tensor names',/(?:^|\.)(?:router|routing)(?:\.|_)/],
 ['Cross-attention tensor names',/(?:cross_attn|crossattention|encoder_attn)\./],
 ['Linear-attention tensor names',/(?:linear_attn|linear_attention)\./],
 ['State-space parameter names',/(?:^|\.)(?:A_log|dt_proj|dt_bias|ssm_state)(?:\.|$)/],
 ['Patch embedding names',/(?:patch_embed|patch_embedding|patch_embeddings)(?:\.|$)/],
 ['Projector / connector names',/(?:^|\.)(?:projector|mm_projector|multi_modal_projector|connector)(?:\.|$)/],
 ['Vision-encoder tensor names',/(?:^|\.)(?:vision_model|vision_tower|vision_backbone|visual)(?:\.|$)/],
 ['Action projection names',/(?:^|\.)(?:action_in_proj|action_out_proj|action_head)(?:\.|$)/],
 ['State projection names',/(?:^|\.)(?:state_proj|state_in_proj)(?:\.|$)/],
 ['Time-conditioning tensor names',/(?:^|\.)(?:action_time_mlp_in|action_time_mlp_out|time_embed|time_embedding|timestep_embedder)(?:\.|$)/],
 ['Encoder tensor names',/(?:^|\.)encoder\./],
 ['Decoder tensor names',/(?:^|\.)decoder\./],
 ['Token embedding names',/(?:embed_tokens|token_embd|word_embeddings|wte)\.weight$/],
 ['Position embedding names',/(?:embed_positions|position_embeddings|pos_embed|positional_embedding)(?:\.|$)/],
 ['Normalization parameter names',/(?:norm|layernorm|layer_norm|ln_\d+)(?:\.weight|\.bias)$/],
 ['Stored quantization-scale names',/(?:^|\.)(?:weight_scale|weight_scale_inv|input_scale|scales)(?:\.|$)/],
];
for(const model of [...index.models].sort((a,b)=>a.id.localeCompare(b.id))){
 const profile=await pinned(model.profile);assert.equal(profile.identity.repository,model.repository);assert.equal(profile.identity.revision,model.revision);profiles.push([model.id,model.profile.sha256]);
 const graph=profile.graph;
 if(graph){
  const observations=graphObservations(graph);
  for(const n of graph.nodes){
   const props=observations.get(n.id)?.properties||[],where='#'+n.id+' '+n.op;
   const fact=(label,detail,unit='operators',location=where)=>add('structure',label,'Recorded graph',unit,'Observed serialized operators and attributes; no runtime execution or block equivalence is implied.',model.id,location,detail);
   const kernel=props.find(p=>p.field==='kernel');
   if(kernel){
    const attrs=Array.isArray(n.attributes)?Object.fromEntries(n.attributes.map(a=>[a.name,a.int_value])):n.attributes||{};
    const weight=n.inputs[n.op==='QLinearConv'?3:1]?.shape,input=n.inputs[0]?.shape,group=attrs.group;
    const depthwise=n.op==='DEPTHWISE_CONV_2D'||(graph.format==='onnx'&&Number.isSafeInteger(group)&&group>1&&group===input?.[1]&&weight?.[1]===1&&weight?.[0]>0&&weight[0]%group===0);
    fact((depthwise?'Depthwise ':'Convolution ')+kernel.value+' kernels',kernel.source+' · '+kernel.value);
    const stride=props.find(p=>p.field==='stride');if(stride&&stride.value.split(' × ').some(v=>Number(v)>1))fact('Strided convolutions',stride.source+' · '+stride.value);
   }
   for(const p of props){
    if(p.field==='fused_activation field'&&p.value==='RELU6')fact('ReLU6 fused fields','fused_activation: RELU6');
    if(p.field==='output code range'&&Number.isFinite(p.lower)&&Number.isFinite(p.upper)&&p.upper>p.lower){
     const label=p.lower===0?'Output ranges starting at zero':p.lower<0&&p.upper>0?'Output ranges spanning zero':null;
     if(label)fact(label,p.value+' · '+p.source,'outputs',where+' · '+p.source.split(': scale=')[0]);
    }
   }
   if(!['','ai.onnx','com.microsoft'].includes(n.domain||''))continue;
   if(/^(QuantizeLinear|DequantizeLinear|QUANTIZE|DEQUANTIZE)$/.test(n.op))fact('Explicit quantization adapters',n.op);
   if(n.op==='DynamicQuantizeLinear')fact('Dynamic quantization operators',n.op);
   if(/^(QLinearConv|QLinearMatMul|ConvInteger|MatMulInteger)$/.test(n.op))fact('Integer compute operators',n.op);
   if(/^(Add|ADD)$/.test(n.op)&&n.inputs.length===2&&n.inputs.every(t=>!t.initializer)&&n.inputs[0].tensor!==n.inputs[1].tensor)fact('Two-input Add joins','Two distinct non-initializer inputs; not a certified residual block.');
   if(/^(Concat|CONCATENATION)$/.test(n.op))fact('Concatenation joins',n.inputs.length+' serialized inputs');
   if(/^(LayerNormalization|InstanceNormalization|BatchNormalization|LAYER_NORM)$/.test(n.op))fact('Normalization operators',n.op);
   if(/^(Attention|MultiHeadAttention|ScaledDotProductAttention)$/.test(n.op))fact('Serialized attention operators',(n.domain||'default')+' · '+n.op);
   if(/^(Resize|RESIZE_BILINEAR|RESIZE_NEAREST_NEIGHBOR)$/.test(n.op))fact('Resize operators',n.op);
   if(/^(If|Loop|Scan|IF|WHILE)$/.test(n.op))fact('Control-flow operators',n.op);
  }
 }
 // Raw tensor names retain modalities and file identity that normalized templates may erase.
 const projections=new Map();
 for(const t of [...profile.tensors,...(profile.excluded_tensors||[])]){
  const where=(t.file?t.file+': ':'')+t.name,shape=Array.isArray(t.shape)?t.shape.join(' × '):'unknown shape',detail='['+shape+'] · '+t.dtype;
  for(const [label,pattern]of tensorRules)if(pattern.test(t.name))add('tensor',label,'Tensor-name pattern','tensor records','Matched serialized names and shapes. Names suggest a role; execution, attention head count and weight equality are not established.',model.id,where,detail);
  const match=t.name.match(/^(.*\.)(q_proj|k_proj)\.weight$/);
  if(match&&t.shape?.length===2&&t.shape.every(d=>Number.isSafeInteger(d)&&d>0)){
   const key=(t.file||'')+'|'+match[1];if(!projections.has(key))projections.set(key,{});projections.get(key)[match[2]]={where,shape:t.shape};
  }
 }
 for(const pair of projections.values())if(pair.q_proj&&pair.k_proj&&pair.q_proj.shape[1]===pair.k_proj.shape[1]&&pair.q_proj.shape[0]!==pair.k_proj.shape[0])add('tensor','Unequal Q/K projection row counts','Recorded tensor shapes','projection pairs','Same-prefix Q/K matrices have equal second dimensions but unequal stored row counts. This alone does not establish GQA or the number of heads.',model.id,pair.q_proj.where+' + '+pair.k_proj.where,'Q ['+pair.q_proj.shape.join(' × ')+'] · K ['+pair.k_proj.shape.join(' × ')+']');
}
const data={schema:'deepbom.atlas_evidence.v1',snapshot:index.snapshot,index_sha256:catalog.index.sha256,profiles,features:[...features.values()].sort((a,b)=>a.id.localeCompare(b.id)).map(f=>({...f,members:[...f.members.values()].map(m=>({id:m.id,count:m.locations.size,examples:[...m.locations].slice(0,3).map(([location,detail])=>({location,detail}))}))}))};
if(check){
 const count=(feature,repo)=>data.features.find(f=>f.label===feature)?.members.find(m=>m.id===index.models.find(m=>m.repository===repo)?.id)?.count||0;
 assert.equal(count('Depthwise 5 × 5 kernels','google/tflite-mobilenet-v2-int8'),0);
 assert.equal(count('Depthwise 5 × 5 kernels','google/tflite-efficientnet-lite0-int8'),9);
 assert.equal(count('Action projection names','lerobot/smolvla_base'),4);
 assert.equal(count('Unequal Q/K projection row counts','lerobot/smolvla_base'),24);
 assert.equal(count('ReLU6 fused fields','google/tflite-mobilenet-v2-int8'),0);
 assert.equal(count('Output ranges starting at zero','google/tflite-mobilenet-v2-int8'),36);
 assert.equal(count('Action projection names','openvla/openvla-7b'),0,'A declared action model need not have named action projections');
}
const raw=Buffer.from(JSON.stringify(data)+'\n'),compressed=gzipSync(raw,{level:9}),file='atlas-evidence-'+digest(raw).slice(0,16)+'.json.gz';
const descriptor={file,sha256:digest(compressed),decoded_sha256:digest(raw),bytes:compressed.length,decoded_bytes:raw.length,snapshot:data.snapshot,index_sha256:data.index_sha256};
const target=new URL('../web/lib/model-atlas-topology.js',import.meta.url),source=await readFile(target,'utf8'),line='export const ATLAS_EVIDENCE = '+JSON.stringify(descriptor)+';';
if(check){assert.deepEqual(await readFile(new URL(file,evidenceRoot)),compressed,'Atlas evidence is stale');assert(source.includes(line),'Atlas evidence pin is stale');}
else{await mkdir(evidenceRoot,{recursive:true});await writeFile(new URL(file,evidenceRoot),compressed);await writeFile(target,source.includes('export const ATLAS_EVIDENCE =')?source.replace(/^export const ATLAS_EVIDENCE = .*;$/m,line):line+'\n'+source);}
console.log(JSON.stringify({status:check?'verified':'built',models:profiles.length,features:data.features.length,memberships:data.features.reduce((n,f)=>n+f.members.length,0),bytes:compressed.length,file}));
