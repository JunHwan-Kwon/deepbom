import {integerComputeGraph} from './model-search-integer.js';
import {perTensor8BitContract} from './quantization-math.js';
import {graphObservations} from './search-graph-observations.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';

export const GRAPH_METHOD = 'deepbom.graph_search.v1';
const hash = value => sha256TextHex(canonicalJson(value));
const pct = (n,d) => d ? 100*n/d : null;
const same = (a,b) => canonicalJson(a) === canonicalJson(b);
const standard = n => ['', 'ai.onnx'].includes(n.domain);
const families = {CONV_2D:'Conv',DEPTHWISE_CONV_2D:'DepthwiseConv',FULLY_CONNECTED:'Gemm',ADD:'Add',MUL:'Mul',RELU:'Relu',RELU6:'Relu6',CONCATENATION:'Concat',RESHAPE:'Reshape',TRANSPOSE:'Transpose',MAX_POOL_2D:'MaxPool',AVERAGE_POOL_2D:'AveragePool',SOFTMAX:'Softmax',LOGISTIC:'Sigmoid',QUANTIZE:'QuantizeLinear',DEQUANTIZE:'DequantizeLinear'};
function dimensions(shape) {return Array.isArray(shape) ? shape.map(d=>Number.isSafeInteger(d)&&d>=0?d:null) : null;}
function attributes(op) {
  if (Array.isArray(op.onnx_attributes)) return op.onnx_attributes.map(a=>{
    const {tensor_value,...rest}=a;
    return {...rest,...(tensor_value?{tensor_attribute_digest:hash(tensor_value)}:{})};
  });
  return op.builtin_options || op.options || op.attributes || {spatial:op.spatial_options||null,fused_activation:op.fused_activation||null,axis:op.axis??null,version:op.version??null};
}

/** Graph identity uses ports and attributes, never tensor names as an operator. */
export function graphFromAnalysis(analysis) {
  if (!Array.isArray(analysis?.ops) || !analysis.ops.length) return null;
  const tensors=new Map((analysis.tensors||[]).map((t,i)=>[t.index??t.id??i,t]));
  const byName=new Map((analysis.tensors||[]).map(t=>[t.name,t]));
  const ref=(id,name)=>{
    const t=name?byName.get(name):tensors.get(id);
    let quantization;
    if(analysis.format==='tflite'&&t){
      try {const {qmin,qmax,scale,zeroPoint}=perTensor8BitContract([t],t.index);quantization={qmin,qmax,scale,zeroPoint};} catch {}
    }
    return {...(quantization?{quantization}:{}),tensor:name != null ? name : `tensor:${id}`,shape:dimensions(t?.shape),dtype:t?.dtype||null,
      initializer:!!(t?.is_initializer || t?.is_constant || t?.constant_buffer || t?.buffer_bytes>0 || t?.buffer_size>0)};
  };
  const nodes=analysis.ops.map((op,i)=>({id:i,original_index:op.index??i,name:op.graph_node_name||'',
    op:op.name||'UNKNOWN',domain:op.domain||'',opset:op.onnx_imported_opset??null,
    unexpanded_function:!!op.onnx_model_local_function,attributes:attributes(op),inputs:(op.input_names||op.inputs||[]).map((x,p)=>ref(op.inputs?.[p],op.input_names?x:null)),
    outputs:(op.output_names||op.outputs||[]).map((x,p)=>ref(op.outputs?.[p],op.output_names?x:null))}));
  const interfaces=rows=>(rows||[]).map(t=>typeof t==='number'?`tensor:${t}`:analysis.format==='onnx'?t.name:`tensor:${t.index??t.id}`);
  return validateGraph({schema:GRAPH_METHOD,format:analysis.format||'tflite',nodes,
    inputs:interfaces(analysis.inputs),outputs:interfaces(analysis.outputs),
    attribute_coverage:analysis.format==='onnx'?'serialized_onnx_attributes':'reported_tflite_options_partial',
    scope:'Serialized main graph; nested graphs and model-local function bodies are not expanded.',
    nested_scopes:nodes.filter(n=>n.unexpanded_function||Array.isArray(n.attributes)&&n.attributes.some(a=>a.has_graph||a.graph_count)).map(n=>n.id)});
}
export function validateGraph(graph) {
  if (graph?.schema!==GRAPH_METHOD || !Array.isArray(graph.nodes) || graph.nodes.length>20000) throw Error('Graph search requires at most 20,000 serialized operators.');
  const ids=new Set(),produced=new Set();
  for (const n of graph.nodes) {
    if (!Number.isSafeInteger(n.id)||ids.has(n.id)||typeof n.op!=='string'||n.op.length>256) throw Error('Invalid graph node identity.');
    ids.add(n.id);
    for(const direction of ['inputs','outputs']) {
      if(!Array.isArray(n[direction])||n[direction].length>4096)throw Error('Graph port limit exceeded.');
      for(const t of n[direction]) {
        if(typeof t.tensor!=='string'||t.tensor.length>4096||t.shape!=null&&(!Array.isArray(t.shape)||t.shape.length>64||t.shape.some(d=>d!==null&&(!Number.isSafeInteger(d)||d<0))))throw Error('Invalid graph tensor port.');
        if(t.quantization){const q=t.quantization,domain=t.dtype==='UINT8'?[0,255]:t.dtype==='INT8'?[-128,127]:null;
          if(!domain||q.qmin!==domain[0]||q.qmax!==domain[1]||!Number.isFinite(q.scale)||q.scale<=0||!Number.isSafeInteger(q.zeroPoint)||q.zeroPoint<q.qmin||q.zeroPoint>q.qmax||![q.qmin,q.qmax].every(c=>Number.isFinite(q.scale*(c-q.zeroPoint))))throw Error('Invalid graph quantization observation.');
        }
        if(direction==='outputs'&&t.tensor){if(produced.has(t.tensor))throw Error('Graph tensor has multiple producers.');produced.add(t.tensor);}
      }
    }
    if(canonicalJson(n.attributes).length>1024*1024)throw Error('Graph attribute limit exceeded.');
  }
  if(!['inputs','outputs'].every(k=>Array.isArray(graph[k])&&graph[k].every(x=>typeof x==='string')))throw Error('Invalid graph interface.');
  return graph;
}
export function graphView(graph,view) {
  validateGraph(graph);
  const normalized=view==='compute_skeleton'?integerComputeGraph(graph):{nodes:graph.nodes,ledger:[]};
  const nodes=normalized.nodes.map(n=>({...n,inputs:n.inputs.map(t=>({...t})),outputs:n.outputs.map(t=>({...t}))})),removed=[...normalized.ledger],aliases=new Map();
  const resolve=t=>{const seen=new Set();while(aliases.has(t)&&!seen.has(t)){seen.add(t);t=aliases.get(t);}return t;};
  if(view==='compute_skeleton')for(const n of nodes){
    // This view removes storage adapters for search only. It is never called an
    // equivalent executable graph: quantization loses information.
    if(standard(n)&&['QuantizeLinear','DequantizeLinear','Identity'].includes(n.op)&&n.inputs[0]?.tensor&&n.outputs.length===1&&!graph.outputs.includes(n.outputs[0].tensor)){
      aliases.set(n.outputs[0].tensor,n.inputs[0].tensor);removed.push({node:n.id,op:n.op,attributes:n.attributes,parameter_inputs:n.inputs.slice(1)});
    }
  }
  if(view==='compute_skeleton'){
    const topo=topology({...graph,nodes}),byId=new Map(nodes.map(n=>[n.id,n]));
    for(const n of nodes)if(standard(n)&&n.op==='BatchNormalization'&&n.outputs.length===1&&!graph.outputs.includes(n.inputs[0]?.tensor)){
      const previous=topo.producer.get(n.inputs[0]?.tensor),conv=byId.get(previous?.node);
      const training=Array.isArray(n.attributes)?n.attributes.find(a=>a.name==='training_mode')?.int_value:1;
      if(conv?.op==='Conv'&&standard(conv)&&(training??0)===0&&topo.consumers.get(n.inputs[0].tensor)?.length===1){
        aliases.set(n.outputs[0].tensor,n.inputs[0].tensor);removed.push({node:n.id,op:n.op,attributes:n.attributes,parameter_inputs:n.inputs.slice(1),rewrite:'inference Conv-BN retrieval collapse; numeric fold requires separate value verification'});
      }
    }
  }
  const removedIds=new Set(removed.filter(n=>!n.rewrite||n.op==='BatchNormalization').map(n=>n.node));
  const kept=nodes.filter(n=>!removedIds.has(n.id));
  for(const n of kept){n.inputs=n.inputs.map(t=>({...t,tensor:resolve(t.tensor)}));if(view==='compute_skeleton'&&standard(n)&&['QLinearConv','QLinearMatMul'].includes(n.op)){
    removed.push({node:n.id,op:n.op,parameter_inputs:[1,2,4,5,6,7].map(i=>n.inputs[i]).filter(Boolean),rewrite:'compute ports only'});
    n.inputs=[n.inputs[0],n.inputs[3],...(n.op==='QLinearConv'&&n.inputs[8]?[n.inputs[8]]:[])];n.op=n.op==='QLinearConv'?'Conv':'MatMul';
  }}
  return {...graph,nodes:kept,outputs:graph.outputs.map(resolve),transformations:removed,view,interpretation:view==='raw'?'Serialized graph observations; matching does not prove equal functions.':'Lossy compute skeleton for candidate retrieval only; quantization adapters are retained in the raw graph and transformation ledger. Reshape and Transpose are retained. Inference Conv-BN collapses are retrieval hypotheses, not verified numeric folds.'};
}
function topology(graph) {
  const producer=new Map(),consumers=new Map();
  for(const n of graph.nodes)for(const [port,t] of n.outputs.entries())if(t.tensor)producer.set(t.tensor,{node:n.id,port});
  const incoming=new Map(),outgoing=new Map(),edges=[];
  for(const n of graph.nodes){incoming.set(n.id,[]);outgoing.set(n.id,[]);}
  for(const n of graph.nodes)for(const [port,t] of n.inputs.entries()){
    if(!consumers.has(t.tensor))consumers.set(t.tensor,[]);consumers.get(t.tensor).push({node:n.id,port});
    const p=producer.get(t.tensor);if(p){const e={from:p.node,output:p.port,to:n.id,input:port};edges.push(e);incoming.get(n.id).push(e);outgoing.get(p.node).push(e);}
  }
  return {producer,consumers,incoming,outgoing,edges};
}
function signature(node,{shape=true,family=false,coarse=false}={}) {
  // Width-independent retrieval drops dimensions, not rank/port count or attrs.
  const tensor=t=>coarse?null:shape?[t.shape,t.dtype]:[t.shape?.length??null];
  return hash([family?(families[node.op]||node.op):node.op,family?'family_only':node.domain,
    family?null:node.opset,family?null:node.attributes,node.inputs.map(tensor),node.outputs.map(tensor)]);
}
function features(graph,{shape=true,family=false}={}) {
  const topo=topology(graph),base=new Map(graph.nodes.map(n=>[n.id,signature(n,{shape,family})]));let labels=base;
  for(let round=0;round<2;round++){
    const before=labels;labels=new Map(graph.nodes.map(n=>[n.id,hash([before.get(n.id),
      topo.incoming.get(n.id).map(e=>[e.input,e.output,before.get(e.from)]).sort(),
      topo.outgoing.get(n.id).map(e=>[e.output,e.input,before.get(e.to)]).sort()])]));
  }
  return {base,labels,topo};
}
function overlap(left,right,frequencies,documents) {
  const counts=values=>{const m=new Map();for(const v of values)m.set(v,(m.get(v)||0)+1);return m;};
  const a=counts(left),b=counts(right);let common=0,weightedCommon=0,wa=0,wb=0;
  const weight=k=>frequencies&&documents?1+Math.log((documents+1)/((frequencies[k]||0)+1)):1;
  for(const [k,n]of a){const w=weight(k);wa+=n*w;const c=Math.min(n,b.get(k)||0);common+=c;weightedCommon+=c*w;}
  for(const [k,n]of b)wb+=n*weight(k);
  return {matched_nodes:common,query_nodes:left.length,candidate_nodes:right.length,similarity:pct(2*common,left.length+right.length),query_coverage:pct(common,left.length),candidate_coverage:pct(common,right.length),rarity_weighted_similarity:pct(2*weightedCommon,wa+wb)};
}
const FAMILY_METHOD='deepbom.operator_family_neighborhoods.v4';
function familyFeatures(graph,trace=false){
  const aliases=new Map(),omitted=[],constantOutputs=new Set(graph.nodes.filter(n=>standard(n)&&n.op==='Constant').flatMap(n=>n.outputs.map(t=>t.tensor)));
  const activations=new Set(['Relu','Relu6','Clip','Sigmoid','Tanh','LeakyRelu','Elu','HardSigmoid','HardSwish','RELU','RELU6','LOGISTIC','TANH','LEAKY_RELU','HARD_SWISH']);
  const resolve=t=>{const seen=new Set();while(aliases.has(t)&&!seen.has(t)){seen.add(t);t=aliases.get(t);}return t;};
  for(const n of graph.nodes)if(standard(n)&&activations.has(n.op)&&n.inputs[0]&&n.outputs.length===1&&n.inputs.slice(1).every(t=>t.initializer||constantOutputs.has(t.tensor))){aliases.set(n.outputs[0].tensor,n.inputs[0].tensor);omitted.push({node:n.id,op:n.op,reason:'activation omitted in coarse retrieval; retained in raw correspondence'});}
  const removed=new Set(omitted.map(n=>n.node));
  const nodes=graph.nodes.filter(n=>!removed.has(n.id)&&!(standard(n)&&n.op==='Constant')).map(original=>{
    const n={...original,inputs:original.inputs.map(t=>({...t,tensor:resolve(t.tensor)}))};
    if(n.domain==='com.microsoft'&&n.opset===1){const ports={QLinearAdd:[0,3],QLinearMul:[0,3],QLinearAveragePool:[0],QLinearGlobalAveragePool:[0]}[n.op];if(ports){omitted.push({node:n.id,op:n.op,reason:'documented contrib compute ports; affine parameters omitted in coarse retrieval'});n.inputs=ports.map(i=>n.inputs[i]);n.op=n.op.slice(7);}}
    // ONNX represents depthwise convolution as grouped Conv. Verify the
    // channel/group contract before classifying it for coarse retrieval.
    const group=Array.isArray(n.attributes)?n.attributes.find(a=>a.name==='group')?.int_value:null;
    const inputShape=n.inputs[0]?.shape,weightShape=n.inputs[1]?.shape;
    if(standard(n)&&n.op==='Conv'&&group>1&&inputShape?.[1]===group&&weightShape?.[1]===1&&weightShape[0]%group===0){
      n.op='DepthwiseConv';omitted.push({node:n.id,op:'Conv',reason:'depthwise family: group equals input channels and weight input channels per group is one'});
    }
    const parameters=n.inputs.filter(t=>t?.initializer||constantOutputs.has(t?.tensor));if(parameters.length)omitted.push({node:n.id,op:n.op,reason:'constant parameter ports omitted in coarse retrieval',ports:parameters.length});
    n.inputs=n.inputs.filter(t=>t&&!t.initializer&&!constantOutputs.has(t.tensor));if(n.op==='Gemm')n.op='MatMul';return n;
  });
  graph={...graph,nodes};
  const topo=topology(graph);let labels=new Map(graph.nodes.map(n=>[n.id,signature(n,{shape:false,family:true,coarse:true})]));const values=[],records=[];
  for(let radius=0;radius<=2;radius++){
    for(const [node,label] of labels){const key=hash([FAMILY_METHOD,radius,label]);values.push(key);if(trace)records.push({key,node,radius});}
    if(radius===2)break;
    const before=labels;labels=new Map(graph.nodes.map(n=>[n.id,hash([before.get(n.id),topo.incoming.get(n.id).map(e=>[e.input,e.output,before.get(e.from)]).sort(),topo.outgoing.get(n.id).map(e=>[e.output,e.input,before.get(e.to)]).sort()])]));
  }
  return {values,omitted,graph,records};
}
// Retrieval has a separate contract from the strict alignment used by lineage.
// Preserve spatial design and port topology, but omit width/storage annotations
// and activation representation that conversion can fuse into an operator.
export const SKELETON_METHOD='deepbom.compute_neighborhoods.v5';
function skeletonFeatures(skeleton,family,trace=false){
  const aliases=new Map(),omitted=[...skeleton.transformations.map(n=>({node:n.node,op:n.op,reason:n.rewrite||'storage adapter omitted for retrieval',parameter_ports:n.parameter_inputs?.length||0})),...family.omitted];
  const adapters=new Set(['QuantizeLinear','DequantizeLinear','Identity','QUANTIZE','DEQUANTIZE']);
  const removed=new Set();
  for(const n of family.graph.nodes)if(standard(n)&&adapters.has(n.op)&&n.inputs[0]?.tensor&&n.outputs.length===1){
    aliases.set(n.outputs[0].tensor,n.inputs[0].tensor);removed.add(n.id);
    omitted.push({node:n.id,op:n.op,reason:'storage adapter omitted, including graph boundaries; retrieval only'});
  }
  const resolve=t=>{const seen=new Set();while(aliases.has(t)&&!seen.has(t)){seen.add(t);t=aliases.get(t);}return t;};
  const nodes=family.graph.nodes.filter(n=>!removed.has(n.id)).map(n=>({...n,inputs:n.inputs.map(t=>({...t,tensor:resolve(t.tensor)}))}));
  const original=new Map(skeleton.nodes.map(n=>[n.id,n]));
  const descriptor=n=>{
    const source=original.get(n.id),a=n.attributes;
    const contrib=n.domain==='com.microsoft'&&n.opset===1&&['QLinearAdd','QLinearMul','QLinearAveragePool','QLinearGlobalAveragePool'].includes(source?.op);
    const known=standard(n)||contrib,op=known?(families[n.op]||n.op):n.op;
    let design=Array.isArray(a)?Object.fromEntries(a.map(x=>[x.name,
      x.int_value??x.float_value??x.string_value??(x.int_values?.length?x.int_values:x.float_values?.length?x.float_values:x.string_values?.length?x.string_values:x.tensor_attribute_digest??null)]).sort(([a],[b])=>a.localeCompare(b))):a;
    const tflite=skeleton.format==='tflite';
    if(known&&['Conv','DepthwiseConv'].includes(op)){
      const weight=source?.inputs[1]?.shape;
      const kernel=tflite?(weight?.length===4?weight.slice(1,3):null):(design.kernel_shape??weight?.slice(2)??null);
      const rank=kernel?.length,ones=rank?Array(rank).fill(1):null;
      const strides=tflite?(a?.spatial?.strides??null):(design.strides??ones);
      const dilations=tflite?(a?.spatial?.dilations??null):(design.dilations??ones);
      const mode=tflite?({same:'SAME_UPPER',valid:'VALID'}[a?.spatial?.padding]??'UNKNOWN'):(design.auto_pad??'NOTSET');
      const shape=source?.inputs[0]?.shape,spatial=tflite?shape?.slice(1,-1):shape?.slice(2);
      let padding=mode==='NOTSET'?(design.pads??(rank?Array(rank*2).fill(0):null)):mode==='VALID'?(rank?Array(rank*2).fill(0):null):{mode};
      // ONNX and TFLite SAME use ceil(input / stride). Resolve only with
      // concrete spatial sizes; retain asymmetry and unknowns. SAME_LOWER is
      // distinct when the extra cell is on the leading edge.
      if(['SAME_UPPER','SAME_LOWER'].includes(mode)&&rank&&spatial?.length===rank&&[spatial,kernel,strides,dilations].every(xs=>xs?.length===rank&&xs.every(v=>Number.isSafeInteger(v)&&v>0))){
        const total=kernel.map((k,i)=>Math.max(0,(Math.ceil(spatial[i]/strides[i])-1)*strides[i]+(k-1)*dilations[i]+1-spatial[i]));
        if(total.every(Number.isSafeInteger)){
          const begin=total.map(t=>mode==='SAME_LOWER'?Math.ceil(t/2):Math.floor(t/2));
          padding=[...begin,...total.map((t,i)=>t-begin[i])];
        }
      }
      const group=Array.isArray(a)?design.group??1:1;
      const consumed=tflite?['spatial','fused_activation','axis','version']:['auto_pad','kernel_shape','strides','dilations','pads','group'];
      const extra=Object.fromEntries(Object.entries(design||{}).filter(([k])=>!consumed.includes(k)));
      if(!tflite&&mode!=='NOTSET'&&design.pads!=null)extra.conflicting_explicit_pads=design.pads;
      design={...extra,kernel_shape:kernel,strides,dilations,padding,grouping:op==='DepthwiseConv'?'depthwise':group===1?'dense':'grouped'};
      omitted.push({node:n.id,op:source.op,reason:'convolution geometry normalized to spatial-axis order; concrete SAME padding resolved',padding});
    }else if(known&&tflite){
      // Partial TFLite options cannot certify full operator equivalence. Keep
      // reported axes/spatial settings, omit only empty annotations and the
      // activation/version metadata already outside this retrieval contract.
      design=Object.fromEntries(Object.entries(a||{}).filter(([k,v])=>!['fused_activation','version'].includes(k)&&v!=null));
    }
    return hash([SKELETON_METHOD,op,known?'compute':n.domain,known?null:n.opset,design,n.inputs.length,n.outputs.length]);
  };
  const graph={...family.graph,nodes},topo=topology(graph),commutative=new Set(nodes.filter(n=>n.inputs.length===2&&n.outputs.length===1&&['Add','Mul','ADD','MUL'].includes(n.op)&&(standard(n)||n.domain==='com.microsoft'&&n.opset===1&&['QLinearAdd','QLinearMul'].includes(original.get(n.id)?.op))).map(n=>n.id));
  for(const id of commutative)omitted.push({node:id,op:original.get(id).op,reason:'commutative operand order omitted for retrieval; raw ports retained'});
  let labels=new Map(nodes.map(n=>[n.id,descriptor(n)]));const values=[],records=[];
  for(let radius=0;radius<=2;radius++){
    for(const [node,label] of labels){const key=hash([SKELETON_METHOD,radius,label]);values.push(key);if(trace)records.push({key,node,radius});}
    if(radius===2)break;
    const before=labels;labels=new Map(nodes.map(n=>[n.id,hash([before.get(n.id),
      topo.incoming.get(n.id).map(e=>[commutative.has(n.id)?0:e.input,e.output,before.get(e.from)]).sort(),
      topo.outgoing.get(n.id).map(e=>[e.output,commutative.has(e.to)?0:e.input,before.get(e.to)]).sort()])]));
  }
  return {values,omitted,graph,records};
}
export function graphSummary(graph) {
  if(!graph)return null;
  const raw=graphView(graph,'raw'),skeleton=graphView(graph,'compute_skeleton'),family=familyFeatures(skeleton),compute=skeletonFeatures(skeleton,family);
  return {method:GRAPH_METHOD,node_count:raw.nodes.length,edge_count:topology(raw).edges.length,
    raw:[...features(raw).labels.values()],width_independent:compute.values,width_independent_method:SKELETON_METHOD,width_independent_normalization:compute.omitted,
    family_graph:family.values,family_graph_method:FAMILY_METHOD,family_normalization:family.omitted,
    operators:raw.nodes.map(n=>`${n.domain}:${n.op}`),nested_scopes:graph.nested_scopes?.length||0};
}
export function graphCorpusStatistics(models,snapshot) {
  const frequencies={},family_frequencies={},width_frequencies={},graphs=models.map(m=>m.summary?.graph).filter(Boolean);
  for(const g of graphs)for(const key of new Set(g.raw))frequencies[key]=(frequencies[key]||0)+1;
  for(const g of graphs)for(const key of new Set(g.family_graph||[]))family_frequencies[key]=(family_frequencies[key]||0)+1;
  for(const g of graphs)if(g.width_independent_method===SKELETON_METHOD)for(const key of new Set(g.width_independent))width_frequencies[key]=(width_frequencies[key]||0)+1;
  return {method:GRAPH_METHOD,family_graph_method:FAMILY_METHOD,width_independent_method:SKELETON_METHOD,snapshot,documents:graphs.length,frequencies,family_frequencies,width_frequencies};
}
export function compareGraphSummaries(a,b,corpus=null) {
  if(!a||!b)return {status:'not_assessed',reason:'serialized_graph_missing',similarity:null};
  return {status:'assessed',method:GRAPH_METHOD,...overlap(a.raw,b.raw,corpus?.frequencies,corpus?.documents),
    width_independent:a.width_independent_method===SKELETON_METHOD&&b.width_independent_method===SKELETON_METHOD?{...overlap(a.width_independent,b.width_independent,corpus?.width_independent_method===SKELETON_METHOD?corpus.width_frequencies:null,corpus?.width_independent_method===SKELETON_METHOD?corpus.documents:null),method:SKELETON_METHOD,feature_unit:'compute neighborhoods at radii 0, 1 and 2; counts are features, not unique operators'}:{status:'not_assessed',reason:'compute_neighborhood_method_mismatch',similarity:null},operator_inventory:overlap(a.operators,b.operators),
    operator_family_graph:a.family_graph&&b.family_graph&&a.family_graph_method===b.family_graph_method?{...overlap(a.family_graph,b.family_graph,corpus?.family_graph_method===a.family_graph_method?corpus?.family_frequencies:null,corpus?.family_graph_method===a.family_graph_method?corpus?.documents:null),method:a.family_graph_method||'deepbom.operator_family_neighborhoods.v1',feature_unit:a.family_graph_method===FAMILY_METHOD?'operator neighborhoods at radii 0, 1 and 2; counts describe features, not unique nodes':'two-hop neighborhoods'}:null,
    corpus:corpus?{snapshot:corpus.snapshot,documents:corpus.documents}:null,
    boundary:'Two-hop port-labelled graph neighborhood overlap; not a graph-isomorphism or ancestry proof.'};
}
export function compareGraphs(a,b,{view='raw',corpus=null}={}) {
  if(!a||!b)return {status:'not_assessed',reason:'serialized_graph_missing'};
  if(!['raw','compute_skeleton'].includes(view))throw Error('Unknown graph view.');
  const left=graphView(a,view),right=graphView(b,view),fa=features(left),fb=features(right),wa=features(left,{shape:false}),wb=features(right,{shape:false});
  const pairs=[],usedA=new Set(),usedB=new Set();
  function align(labelsA,labelsB,basis) {
    const bucket=(nodes,labels,used)=>{const out=new Map();for(const n of nodes)if(!used.has(n.id)){const k=labels.get(n.id);if(!out.has(k))out.set(k,[]);out.get(k).push(n);}return out;};
    const aa=bucket(left.nodes,labelsA,usedA),bb=bucket(right.nodes,labelsB,usedB);
    for(const [k,ns]of aa){const other=bb.get(k);if(ns.length===1&&other?.length===1){usedA.add(ns[0].id);usedB.add(other[0].id);pairs.push({query:ns[0].id,candidate:other[0].id,basis});}}
  }
  align(fa.labels,fb.labels,'unique_two_hop_neighborhood');
  align(wa.labels,wb.labels,'unique_width_independent_neighborhood');
  align(fa.base,fb.base,'unique_operator_attributes_and_ports');
  align(wa.base,wb.base,'unique_operator_attributes_and_ranks');
  // Extend unique anchors along corresponding ports. Repeated blocks are not
  // arbitrarily paired by value or by their occurrence number.
  for(let cursor=0;cursor<pairs.length;cursor++){
    const anchor=pairs[cursor];
    for(const direction of ['incoming','outgoing']){
      const le=fa.topo[direction].get(anchor.query),re=fb.topo[direction].get(anchor.candidate);
      for(const e of le){const options=re.filter(r=>r.input===e.input&&r.output===e.output);if(options.length!==1)continue;
        const l=direction==='incoming'?e.from:e.to,r=direction==='incoming'?options[0].from:options[0].to;
        if(usedA.has(l)||usedB.has(r)||wa.base.get(l)!==wb.base.get(r))continue;
        usedA.add(l);usedB.add(r);pairs.push({query:l,candidate:r,basis:'anchored_port_and_operator_descriptor'});
      }
    }
  }
  const map=new Map(pairs.map(p=>[p.query,p.candidate])),edges=new Set(fb.topo.edges.map(e=>canonicalJson([e.from,e.output,e.to,e.input])));
  const matchedEdges=fa.topo.edges.filter(e=>edges.has(canonicalJson([map.get(e.from)??null,e.output,map.get(e.to)??null,e.input])));
  const lm=new Map(left.nodes.map(n=>[n.id,n])),rm=new Map(right.nodes.map(n=>[n.id,n]));
  for(const p of pairs){const l=lm.get(p.query),r=rm.get(p.candidate);p.query_name=l.name;p.candidate_name=r.name;p.operator=l.op;
    p.shape_equal=same(l.inputs.map(t=>t.shape),r.inputs.map(t=>t.shape))&&same(l.outputs.map(t=>t.shape),r.outputs.map(t=>t.shape));
    p.serialized_descriptor_equal=fa.base.get(l.id)===fb.base.get(r.id);
    p.relation=p.serialized_descriptor_equal?'same_serialized_operator':p.shape_equal?'storage_or_schema_difference':'dimension_difference';
  }
  const unpairedA=left.nodes.filter(n=>!usedA.has(n.id)).map(n=>({id:n.id,name:n.name,op:n.op})),unpairedB=right.nodes.filter(n=>!usedB.has(n.id)).map(n=>({id:n.id,name:n.name,op:n.op}));
  const allPairs=pairs.length===left.nodes.length&&pairs.length===right.nodes.length;
  // Interface producer/port binding participates; a swapped output is not exact.
  const boundary=(graph,topo,convert)=>graph.outputs.map(t=>{const p=topo.producer.get(t);return p?[convert(p.node)??null,p.port]:['external',graph.inputs.indexOf(t)];});
  const inputsBound=left.nodes.every(n=>{const other=rm.get(map.get(n.id));return other&&n.inputs.every((t,i)=>fa.topo.producer.has(t.tensor)||left.inputs.indexOf(t.tensor)===right.inputs.indexOf(other.inputs[i]?.tensor));});
  const exact=allPairs&&pairs.every(p=>p.serialized_descriptor_equal)&&matchedEdges.length===fa.topo.edges.length&&matchedEdges.length===fb.topo.edges.length&&same(boundary(left,fa.topo,n=>map.get(n)),boundary(right,fb.topo,n=>n))&&inputsBound&&left.inputs.length===right.inputs.length;
  const regions=[];for(const p of [...pairs].sort((x,y)=>x.query-y.query)){const last=regions.at(-1);if(last&&last.relation===p.relation&&last.query_end+1===p.query&&last.candidate_end+1===p.candidate){last.query_end=p.query;last.candidate_end=p.candidate;last.nodes++;}else regions.push({query_start:p.query,query_end:p.query,candidate_start:p.candidate,candidate_end:p.candidate,nodes:1,relation:p.relation});}
  return {method:GRAPH_METHOD,status:'assessed',view,similarity:compareGraphSummaries(graphSummary(left),graphSummary(right),corpus),
    correspondence:{paired_nodes:pairs.length,query_coverage:pct(pairs.length,left.nodes.length),candidate_coverage:pct(pairs.length,right.nodes.length),matched_edges:matchedEdges.length,query_edges:fa.topo.edges.length,candidate_edges:fb.topo.edges.length,normalized_descriptor_graph_match:view!=='raw'&&exact,exact_serialized_main_graph:view==='raw'&&exact&&[left,right].every(g=>g.nodes.every(n=>['','ai.onnx'].includes(n.domain||'')&&!n.unexpanded_function&&!(Array.isArray(n.attributes)&&n.attributes.some(a=>a.tensor_attribute_digest))&&[...n.inputs,...n.outputs].every(t=>!t.tensor||t.dtype&&t.shape?.every(d=>d!==null))))&&left.attribute_coverage==='serialized_onnx_attributes'&&right.attribute_coverage==='serialized_onnx_attributes'&&!left.nested_scopes?.length&&!right.nested_scopes?.length},
    changes:{dimensions:pairs.filter(p=>!p.shape_equal).length,unpaired_query_nodes:unpairedA,unpaired_candidate_nodes:unpairedB,unmatched_query_edges:fa.topo.edges.length-matchedEdges.length,unmatched_candidate_edges:fb.topo.edges.length-matchedEdges.length},pairs,regions,
    normalization:{query:left.transformations,candidate:right.transformations},
    boundary:'Unique structural correspondences only. Repeated or changed neighborhoods may remain ambiguous. Node regions use serialized positions, not inferred backbone/head labels. Unpaired nodes are not automatically additions or retraining. '+left.interpretation};
}

// Explain the same multiset and IDF weights used by retrieval. A repeated
// neighborhood has multiple possible locations; it is never a unique alignment.
export function explainGraphSearch(a,b,{basis='family',corpus=null}={}) {
  if(!a||!b||!['family','skeleton','raw'].includes(basis))return null;
  const trace=graph=>{
    if(basis==='raw'){const raw=graphView(graph,'raw');return {graph:raw,records:[...features(raw).labels].map(([node,key])=>({key,node,radius:2}))};}
    const skeleton=graphView(graph,'compute_skeleton'),family=familyFeatures(skeleton,true);
    return basis==='family'?family:skeletonFeatures(skeleton,family,true);
  };
  const left=trace(a),right=trace(b),frequencies=basis==='family'?(corpus?.family_graph_method===FAMILY_METHOD?corpus.family_frequencies:null):basis==='skeleton'?(corpus?.width_independent_method===SKELETON_METHOD?corpus.width_frequencies:null):corpus?.frequencies;
  const weight=k=>frequencies&&corpus?.documents?1+Math.log((corpus.documents+1)/((frequencies[k]||0)+1)):1;
  const groups=new Map();
  for(const [side,source]of [['query',left],['candidate',right]])for(const record of source.records){
    if(!groups.has(record.key))groups.set(record.key,{key:record.key,radius:record.radius,query:[],candidate:[],weight:weight(record.key)});
    groups.get(record.key)[side].push(record.node);
  }
  for(const source of [left,right]){source.topo=topology(source.graph);source.byId=new Map(source.graph.nodes.map(n=>[n.id,n]));source.byNode=new Map();for(const r of source.records){if(!source.byNode.has(r.node))source.byNode.set(r.node,[]);source.byNode.get(r.node).push(r.key);}}
  const inputBoundary=(source,n)=>n.inputs.some(t=>source.graph.inputs.includes(t.tensor))?'Graph input':'No upstream operator';
  const outputBoundary=(source,n)=>n.outputs.some(t=>source.graph.outputs.includes(t.tensor))?'Graph output':'No downstream operator';
  const describe=(source,id,radius)=>{
    const {topo,byId}=source,n=byId.get(id);
    const op=n=>basis==='raw'?n.op:(families[n.op]||n.op);
    if(radius===0)return op(n);
    const before=[...new Set(topo.incoming.get(id).map(e=>op(byId.get(e.from))))].join(' + ')||inputBoundary(source,n),after=[...new Set(topo.outgoing.get(id).map(e=>op(byId.get(e.to))))].join(' + ')||outputBoundary(source,n);
    return before+' → '+op(n)+' → '+after;
  };
  let denominator=0,numerator=0;
  const rows=[...groups.values()].map(row=>{
    row.matched=Math.min(row.query.length,row.candidate.length);row.contribution=2*row.matched*row.weight;
    denominator+=(row.query.length+row.candidate.length)*row.weight;numerator+=row.contribution;
    row.label=describe(row.query.length?left:right,(row.query.length?row.query:row.candidate)[0],row.radius);return row;
  });
  for(const row of rows)row.score_points=denominator?100*row.contribution/denominator:0;
  rows.sort((a,b)=>b.score_points-a.score_points||b.radius-a.radius||a.key.localeCompare(b.key));
  const strip=(source,original)=>{
    const observations=graphObservations(original);
    return source.graph.nodes.map(n=>({id:n.id,op:basis==='raw'?n.op:(families[n.op]||n.op),features:source.byNode.get(n.id)||[],...observations.get(n.id),
      incoming:source.topo.incoming.get(n.id).map(e=>e.from),outgoing:source.topo.outgoing.get(n.id).map(e=>e.to),input_boundary:inputBoundary(source,n),output_boundary:outputBoundary(source,n)}));
  };
  return {basis,similarity:denominator?100*numerator/denominator:0,query:strip(left,a),candidate:strip(right,b),rows,
    matched_features:rows.reduce((n,r)=>n+r.matched,0),query_features:left.records.length,candidate_features:right.records.length,
    snapshot:corpus?.snapshot||null};
}
