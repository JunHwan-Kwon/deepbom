import {producerMethod} from './lineage-profiles.js';
// Graph-bound constant layouts and Conv/BN/Mul/Add parameter transformations.
// Matching never searches tensor values. Every inferred layout keeps its sources.
const standard=o=>o&&['','ai.onnx'].includes(o.domain||'')&&o.standard_domain!==false;
const at=(o,k,f)=>{const a=o.onnx_attributes?.find(a=>a.name===k);return a?.int_value??a?.float_value??a?.string_value??f;};
const ints=(o,k)=>o.onnx_attributes?.find(a=>a.name===k)?.int_values;
const decimalInts=(o,k)=>o.onnx_attributes?.find(a=>a.name===k)?.int_values_exact_decimal;
const canonical=n=>(n||'').replace(/(?:(?:_quantized|_dequantized|_QuantizeInput))+$/,'');
const opName=o=>(o.graph_node_name||'').replace(/^fused /,'').replace(/_quant$/,'');
const size=s=>s.reduce((a,x)=>a*x,1);
export async function onnxTransformContext(analysis,sourceMap,decode){
 const producers=new Map(),consumers=new Map(),outputs=new Set((analysis.outputs||[]).map(x=>x.name));
 for(const o of analysis.ops||[]){for(const n of o.output_names||[])producers.set(n,producers.has(n)?null:o);for(const n of o.input_names||[]){const a=consumers.get(n)||[];a.push(o);consumers.set(n,a);}}
 const views=new Map();
 async function view(name,seen=new Set()){
  if(sourceMap.get(name))return {source:sourceMap.get(name),origin:name,controls:[],nodes:[]};
  if(views.has(name))return views.get(name);
  if(seen.has(name)||seen.size>16)return null;seen.add(name);
  const o=producers.get(name);if(!standard(o)||o.output_names.length!==1)return null;
  if(['Shape','Gather','Concat'].includes(o.name)){
    let values,dependencies=[],nodes=[o.index],shape;
    if(o.name==='Shape'){
      const t=(analysis.tensors||[]).find(t=>t.name===o.input_names[0]);
      if(!t?.shape?.length||t.shape.some(x=>!Number.isSafeInteger(x)||x<=0))return null;
      const rank=t.shape.length,start=at(o,'start',0),end=at(o,'end',rank);values=t.shape.slice(start<0?Math.max(0,rank+start):Math.min(rank,start),end<0?Math.max(0,rank+end):Math.min(rank,end));shape=[values.length];
    }else{
      const parts=[];for(const name of o.input_names){const v=await view(name,new Set(seen));if(!v)return null;const d=await decode(v.source);if(d.reason||d.values.length>4096||Array.from(d.values).some(x=>!Number.isSafeInteger(x)))return null;parts.push({view:v,values:Array.from(d.values)});dependencies.push(...(v.dependencies||[v.origin]),...v.controls);nodes.push(...v.nodes);}
      if(o.name==='Gather'){
        if(parts.length!==2||parts[0].view.source.dtype!=='INT64'||!['INT32','INT64'].includes(parts[1].view.source.dtype)||parts[0].view.source.shape.length!==1||![0,-1].includes(at(o,'axis',0)))return null;
        values=parts[1].values.map(i=>parts[0].values[i<0?i+parts[0].values.length:i]);if(values.some(x=>x===undefined))return null;shape=parts[1].view.source.shape;
      }else{if(![0,-1].includes(at(o,'axis',0))||parts.some(p=>p.view.source.dtype!=='INT64'||p.view.source.shape.length!==1))return null;values=parts.flatMap(p=>p.values);shape=[values.length];}
    }
    const v={source:{name,dtype:'INT64',shape,visit:async fn=>{for(const x of values)fn(BigInt(x));return {ok:true};}},origin:'expression:'+name,dependencies:[...new Set(dependencies)],controls:[],nodes:[...new Set(nodes)],expression:{output:name,operator:o.name,values,shape,nodes:[...new Set(nodes)],dependencies:[...new Set(dependencies)]}};views.set(name,v);return v;
  }
  if(!['Identity','Unsqueeze','Squeeze','Reshape'].includes(o.name))return null;
  const input=await view(o.input_names[0],seen);if(!input)return null;
  let shape=[...input.source.shape],controls=[...input.controls];
  async function axisValues(){
   if(!Number.isInteger(o.onnx_imported_opset))return null;
   if(o.onnx_imported_opset<13){const a=o.onnx_attributes?.find(a=>a.name==='axes');return a?(Array.isArray(a.int_values)?a.int_values:null):undefined;}
   if(!o.input_names[1])return undefined;
   const s=sourceMap.get(o.input_names[1]);
   if(!s||s.dtype!=='INT64'||s.shape.length!==1)return null;
   const d=await decode(s);if(d.reason)return null;controls.push(s.name);return Array.from(d.values);
  }
  if(o.name==='Unsqueeze'){
   const axes=await axisValues();if(!axes?.length||axes.length>32)return null;const rank=shape.length+axes.length,ax=axes.map(i=>i<0?i+rank:i);
   if(ax.some(i=>!Number.isInteger(i)||i<0||i>=rank)||new Set(ax).size!==ax.length)return null;
   const out=[];let j=0;for(let i=0;i<rank;i++)out.push(ax.includes(i)?1:shape[j++]);shape=out;
  }else if(o.name==='Squeeze'){
   let axes=await axisValues();if(axes===null)return null;if(axes===undefined)axes=shape.flatMap((n,i)=>n===1?[i]:[]);const ax=axes.map(i=>i<0?i+shape.length:i);
   if(ax.some(i=>!Number.isInteger(i)||i<0||i>=shape.length||shape[i]!==1)||new Set(ax).size!==ax.length)return null;shape=shape.filter((_,i)=>!ax.includes(i));
  }else if(o.name==='Reshape'){
   const s=sourceMap.get(o.input_names[1]);if(!s||s.dtype!=='INT64'||s.shape.length!==1)return null;const d=await decode(s);if(d.reason||d.values.length>32)return null;controls.push(s.name);const requested=Array.from(d.values);let infer=-1;
   for(let i=0;i<requested.length;i++){let v=requested[i];if(v===0&&!at(o,'allowzero',0))v=shape[i];if(v===-1){if(infer>=0)return null;infer=i;}else if(!Number.isSafeInteger(v)||v<=0)return null;requested[i]=v;}
   if(infer>=0)requested[infer]=size(shape)/(-size(requested));if(requested.some(x=>!Number.isSafeInteger(x)||x<=0)||size(requested)!==size(shape))return null;shape=requested;
  }
  const result={source:{...input.source,name,shape},origin:input.origin,dependencies:input.dependencies,expression:input.expression,controls,nodes:[...input.nodes,o.index]};views.set(name,result);return result;
 }
 for(const o of analysis.ops||[])for(const n of o.input_names||[])await view(n);
 const plans=new Map();
 for(const conv of analysis.ops||[]){
  if(!standard(conv)||conv.name!=='Conv'||conv.output_names.length!==1)continue;
  // Shared weights cannot select a unique Conv/folding path by tensor name.
  if(consumers.get(conv.input_names[1])?.length!==1)continue;
  const weight=sourceMap.get(conv.input_names[1]);if(!weight||weight.dtype!=='FLOAT32'||weight.shape.length<3)continue;
  const chain=[],parameters=[],controlNames=[],channels=weight.shape[0],rank=weight.shape.length;let end=conv.output_names[0];
  for(let depth=0;depth<12&&!outputs.has(end);depth++){
   const next=consumers.get(end);if(next?.length!==1)break;const o=next[0];if(!standard(o)||o.output_names.filter(Boolean).length!==1)break;
   if(o.name==='BatchNormalization'&&!chain.length&&o.input_names[0]===end&&at(o,'training_mode',0)===0&&Number.isInteger(o.onnx_imported_opset)&&o.onnx_imported_opset>=7&&at(o,'spatial',1)===1){
    const names=o.input_names.slice(1,5);if(names.length!==4||names.some(n=>sourceMap.get(n)?.dtype!=='FLOAT32'||sourceMap.get(n).shape.length!==1||sourceMap.get(n).shape[0]!==channels))break;
    chain.push({kind:'batchnorm',node:o.index,parameters:names,epsilon:at(o,'epsilon',1e-5)});parameters.push(...names);end=o.output_names[0];continue;
   }
   if(!['Mul','Add'].includes(o.name)||o.input_names.length!==2)break;
   const ix=o.input_names.indexOf(end);if(ix<0)break;const v=await view(o.input_names[1-ix]);if(!v||v.source.dtype!=='FLOAT32')break;
   const sh=v.source.shape;if(sh.length>rank)break;const padded=[...Array(rank-sh.length).fill(1),...sh];
   if(padded.some((x,i)=>i===1?![1,channels].includes(x):x!==1))break;
   chain.push({kind:o.name.toLowerCase(),node:o.index,parameter:v.origin,shape:sh,view_nodes:v.nodes,controls:v.controls});parameters.push(v.origin);controlNames.push(...v.controls);end=o.output_names[0];
  }
  if(chain.length)plans.set(weight.name,{conv,weight:weight.name,bias:conv.input_names[2]||null,chain,output:end,parameters:[...new Set(parameters)],controls:[...new Set(controlNames)]});
 }
 return {analysis,sourceMap,views,plans,producers,consumers,decode};
}
const family=o=>standard(o)?({QLinearConv:'Conv',QLinearMatMul:'MatMul'}[o.name]||o.name):o.domain==='com.microsoft'&&o.onnx_imported_opset===1?({QLinearAdd:'Add',QLinearMul:'Mul',QGemm:at(o,'transB',0)===0&&at(o,'alpha',1)===1?'MatMul':'Gemm'}[o.name]||''):'!unsupported';
const port=(o,i)=>o.domain==='com.microsoft'&&o.name==='QGemm'?({3:1,6:2}[i]??null):o.name==='QLinearConv'?({3:1,8:2}[i]??null):o.name==='QLinearMatMul'?i===3?1:null:o.domain==='com.microsoft'&&['QLinearAdd','QLinearMul'].includes(o.name)?i===0?0:i===3?1:null:i;
export async function onnxTransformMatches(left,right){
 const pair=new Map(),plans=new Map(),direct=new Map();
 for(const c of right.analysis.ops||[]){
  const cf=family(c);if(cf==='!unsupported')continue;
  const matches=(left.analysis.ops||[]).filter(b=>family(b)===cf&&((b.graph_node_name&&b.graph_node_name===opName(c))||(c.output_names.length===1&&[b.output_names[0],...[...left.plans.values()].filter(p=>p.conv===b).map(p=>p.output)].filter(Boolean).some(n=>canonical(c.output_names[0])===n))));
  if(matches.length!==1)continue;const b=matches[0];pair.set(c.index,b.index);
  if(cf==='Conv'){
   const p=left.plans.get(b.input_names[1]);
   if(p){
    // A retained BN/Mul/Add consumer is not a fused parameter transform.
    let out=c.output_names[0],next=right.consumers.get(out);
    while(next?.length===1&&standard(next[0])&&['QuantizeLinear','DequantizeLinear'].includes(next[0].name)){out=next[0].output_names[0];next=right.consumers.get(out);}
    if(!(next?.some(o=>standard(o)&&['BatchNormalization','Mul','Add'].includes(o.name))&&canonical(c.output_names[0])===b.output_names[0]))plans.set(c.index,p);
   }
  }
  for(const [i,name]of c.input_names.entries()){
   let n=name;const dq=right.producers.get(n);if(standard(dq)&&dq.name==='DequantizeLinear')n=dq.input_names[0];if(!right.sourceMap.has(n))continue;
   const j=port(c,i);if(j===null)continue;const bn=b.input_names[j];let v=left.sourceMap.get(bn)?{source:left.sourceMap.get(bn),origin:bn,controls:[],nodes:[]}:left.views.get(bn);
   if(!v&&b.name==='Slice'&&b.onnx_imported_opset<10&&j>0&&j<5){
     const key=['','starts','ends','axes','steps'][j],values=decimalInts(b,key)||ints(b,key)?.map(String)||(key==='axes'?(ints(b,'starts')||[]).map((_,i)=>String(i)):key==='steps'?(ints(b,'starts')||[]).map(()=>'1'):null);
     if(values?.length&&values.every(x=>/^-?\d+$/.test(x)&&BigInt(x)>=-(1n<<63n)&&BigInt(x)<(1n<<63n)))v={source:{name:'attribute:'+b.index+':'+key,shape:[values.length],dtype:'INT64',visit:async fn=>{for(const x of values)fn(BigInt(x));return {ok:true};}},origin:'attribute:'+b.index+':'+key,controls:[],nodes:[b.index],expression:{operator:'attribute',node:b.index,attribute:key,values_decimal:values,shape:[values.length],dependencies:[]}};
   }
   if(v){const rows=direct.get(n)||[];rows.push({view:v,reference_op:b.index,candidate_op:c.index,port:j});direct.set(n,rows);}
  }
 }
 for(const [name,rows]of direct){
   if(rows.length<2||new Set(rows.map(r=>r.view.origin)).size<2||rows.some(r=>size(r.view.source.shape)>4096))continue;
   const integer=rows.every(r=>['INT64','UINT64'].includes(r.view.source.dtype));
   const decoded=await Promise.all(rows.map(async r=>{if(!integer)return left.decode(r.view.source);const values=[];const result=await r.view.source.visit(x=>values.push(String(x)));return result?.ok?{values}:{reason:'integer_source_unavailable'};}));const first=decoded[0];
   if(decoded.some(d=>d.reason||JSON.stringify(Array.from(d.values))!==JSON.stringify(Array.from(first.values)))||rows.some(r=>JSON.stringify(r.view.source.shape)!==JSON.stringify(rows[0].view.source.shape)||r.view.source.dtype!==rows[0].view.source.dtype))continue;
   const dependencies=[...new Set(rows.flatMap(r=>r.view.dependencies||[r.view.origin]).filter(n=>left.sourceMap.has(n)))];
   const origin='shared-binding:'+name;const view={...rows[0].view,origin,dependencies,controls:[...new Set(rows.flatMap(r=>r.view.controls))],expression:{operator:'shared_bound_constants',...(integer?{values_decimal:Array.from(first.values)}:{values:Array.from(first.values)}),shape:rows[0].view.source.shape,bindings:rows.map(r=>({origin:r.view.origin,expression:r.view.expression||null,reference_op:r.reference_op,port:r.port})),dependencies}};
   direct.set(name,rows.map(r=>({...r,view})));
 }
 return {pair,plans,direct};
}
export async function evaluateConvTransform(plan,sources,decode,method){
 const w=await decode(sources.get(plan.weight)),bi=plan.bias?await decode(sources.get(plan.bias)):null;
 if(w.reason||w.nonfinite||bi?.reason||bi?.nonfinite)return {reason:'invalid_conv_transform_source'};
 const channels=sources.get(plan.weight).shape[0],per=w.values.length/channels;if(!Number.isInteger(per)||bi&&bi.values.length!==channels)return {reason:'invalid_conv_transform_shape'};
 const values=new Float64Array(w.values),bias=bi?new Float64Array(bi.values):new Float64Array(channels),fp32=producerMethod(method)||['nearest_even_fp32','symmetric_int8_range'].includes(method);
 for(const step of plan.chain){
  if(step.kind==='batchnorm'){
   const ps=await Promise.all(step.parameters.map(n=>decode(sources.get(n))));if(ps.some(p=>p.reason||p.nonfinite||p.values.length!==channels)||!Number.isFinite(step.epsilon)||step.epsilon<0)return {reason:'invalid_batchnorm_fold_contract'};
   for(let c=0;c<channels;c++){const [g,b,m,v]=ps.map(x=>x.values[c]);if(v+step.epsilon<=0)return {reason:'invalid_batchnorm_variance'};
    const f=Math.fround(g/(fp32?Math.fround(Math.sqrt(Math.fround(v+Math.fround(step.epsilon)))):Math.sqrt(v+step.epsilon)));
    for(let i=c*per;i<(c+1)*per;i++)values[i]=Math.fround(values[i]*f);const shift=Math.fround(bias[c]-m);bias[c]=Math.fround((fp32?Math.fround(shift*f):shift*f)+b);
   }
  }else{
   const d=await decode(sources.get(step.parameter));if(d.reason||d.nonfinite||![1,channels].includes(d.values.length))return {reason:'invalid_channel_affine_constant'};
   for(let c=0;c<channels;c++){const p=d.values[d.values.length===1?0:c];if(step.kind==='mul'){for(let i=c*per;i<(c+1)*per;i++)values[i]=Math.fround(values[i]*p);bias[c]=Math.fround(bias[c]*p);}else bias[c]=Math.fround(bias[c]+p);}
  }
 }
 return {values,bias,transformation:{kind:'conv_affine_chain',conv:plan.conv.graph_node_name||plan.conv.index,weight:plan.weight,bias:plan.bias,steps:plan.chain,parameters:plan.parameters,controls:plan.controls,rounding:'each channel Mul/Add rounded to binary32; BatchNorm follows selected procedure',output:plan.output}};
}

// ONNX Softmax <=12 flattens at axis; >=13 normalizes one axis.
// Bind the converter's Flatten -> Softmax -> Reshape control to that exact
// reference operator and its static input shape, never to an unrelated constant.
export function softmaxUpgradeControls(left,right){
 const controls=new Map();
 for(const reshape of right.analysis.ops||[]){
  if(!standard(reshape)||reshape.name!=='Reshape'||reshape.onnx_imported_opset<13||at(reshape,'allowzero',0)!==0)continue;
  const softmax=right.producers.get(reshape.input_names[0]);
  const flatten=softmax&&right.producers.get(softmax.input_names[0]);
  if(!standard(softmax)||softmax.name!=='Softmax'||softmax.onnx_imported_opset<13||![1,-1].includes(at(softmax,'axis',-1))||!standard(flatten)||flatten.name!=='Flatten')continue;
  if(right.consumers.get(flatten.output_names[0])?.length!==1||right.consumers.get(softmax.output_names[0])?.length!==1||right.analysis.outputs?.some(t=>[flatten.output_names[0],softmax.output_names[0]].includes(t.name)))continue;
  const matches=(left.analysis.ops||[]).filter(o=>standard(o)&&o.name==='Softmax'&&o.onnx_imported_opset<=12&&o.onnx_imported_opset>=1&&o.input_names[0]===flatten.input_names[0]&&o.output_names[0]===reshape.output_names[0]);
  if(matches.length!==1)continue;
  const reference=matches[0],tensor=(left.analysis.tensors||[]).find(t=>t.name===reference.input_names[0]),shape=tensor?.shape;
  if(!shape?.length||shape.some(n=>!Number.isSafeInteger(n)||n<=0))continue;
  const axis=x=>x<0?x+shape.length:x;
  const a=axis(at(reference,'axis',1));if(!Number.isInteger(a)||a<0||a>=shape.length||a!==axis(at(flatten,'axis',1)))continue;
  const name=reshape.input_names[1],source=right.sourceMap.get(name);
  if(source?.dtype!=='INT64'||source.shape.length!==1||source.shape[0]!==shape.length||right.consumers.get(name)?.some(o=>o!==reshape))continue;
  const origin='opset-softmax-shape:'+reference.index;
  const view={origin,source:{name:origin,dtype:'INT64',shape:[shape.length],visit:async fn=>{for(const x of shape)fn(BigInt(x));return {ok:true};}},nodes:[reference.index],controls:[],dependencies:[],expression:{operator:'softmax_opset_12_to_13_shape',reference_op:reference.index,candidate_ops:[flatten.index,softmax.index,reshape.index],input:reference.input_names[0],values_decimal:shape.map(String),shape:[shape.length],dependencies:[]}};
  controls.set(name,[{view,reference_op:reference.index,candidate_op:reshape.index,port:1}]);
 }
 return controls;
}
