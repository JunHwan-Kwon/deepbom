import {graphView} from './model-search-graph.js';
import {canonicalJson} from './report-utils.js';
const same=(a,b)=>canonicalJson(a??null)===canonicalJson(b??null);
const aliases={CONV_2D:'Conv',DEPTHWISE_CONV_2D:'DepthwiseConv',FULLY_CONNECTED:'Gemm',ADD:'Add',MUL:'Mul',RELU:'Relu',RELU6:'Relu6',CONCATENATION:'Concat',RESHAPE:'Reshape',TRANSPOSE:'Transpose',MAX_POOL_2D:'MaxPool',AVERAGE_POOL_2D:'AveragePool',SOFTMAX:'Softmax',LOGISTIC:'Sigmoid'};
const family=n=>['','ai.onnx'].includes(n.domain||'')&&!n.unexpanded_function?(aliases[n.op]||n.op):(n.domain||'local')+'::'+n.op;
const concrete=shape=>Array.isArray(shape)&&shape.every(d=>Number.isSafeInteger(d)&&d>=0);
// A bounded, monotonic alignment proposes locations. It never establishes
// executable equivalence, numeric correspondence, or historical lineage.
export function orderedPairs(left,right,score,{maxCells=4_000_000}={}){
 const n=left.length,m=right.length;
 if((n+1)*(m+1)>maxCells)return null;
 let previous=new Int32Array(m+1),current=new Int32Array(m+1);
 const trace=new Uint8Array((n+1)*(m+1));
 for(let j=1;j<=m;j++){previous[j]=-3*j;trace[j]=2;}
 for(let i=1;i<=n;i++){
  current[0]=-3*i;trace[i*(m+1)]=1;
  for(let j=1;j<=m;j++){
   const value=score(left[i-1],right[j-1],i-1,j-1),match=value==null?-1e9:previous[j-1]+value,up=previous[j]-3,back=current[j-1]-3;
   const best=Math.max(match,up,back);current[j]=best;
   trace[i*(m+1)+j]=match===best?0:up===best?1:2;
  }
  [previous,current]=[current,previous];
 }
 const pairs=[];let i=n,j=m;
 while(i||j){const step=trace[i*(m+1)+j];if(step===0){pairs.push([--i,--j]);}else if(step===1)pairs.push([--i,null]);else pairs.push([null,--j]);}
 return pairs.reverse();
}
function fieldDiff(left,right,prefix='',out=[]){
 if(same(left,right))return out;
 if(left&&right&&typeof left==='object'&&typeof right==='object'&&!Array.isArray(left)&&!Array.isArray(right)){
  for(const key of new Set([...Object.keys(left),...Object.keys(right)]))fieldDiff(left[key],right[key],prefix?prefix+'.'+key:key,out);
 }else out.push({field:prefix,query:left??null,candidate:right??null});
 return out;
}
function properties(n){return {operator:n.op,domain:n.domain,opset:n.opset,attributes:Array.isArray(n.attributes)?Object.fromEntries(n.attributes.map(a=>[a.name,a])):n.attributes,inputs:Object.fromEntries(n.inputs.map((t,i)=>[i,{shape:t.shape,dtype:t.dtype,quantization:t.quantization??null}])),outputs:Object.fromEntries(n.outputs.map((t,i)=>[i,{shape:t.shape,dtype:t.dtype,quantization:t.quantization??null}]))};}
export function orderedGraphDiff(query,candidate){
 if(!query||!candidate)return {status:'not_assessed',reason:'Two recorded main graphs are required.'};
 const a=graphView(query,'compute_skeleton'),b=graphView(candidate,'compute_skeleton');
 const af=a.nodes.map(family),bf=b.nodes.map(family);
 const pairs=orderedPairs(a.nodes,b.nodes,(x,y,i,j)=>af[i]!==bf[j]?null:4+(same(x.outputs.map(t=>t.shape),y.outputs.map(t=>t.shape))?3:0)+(x.inputs.length===y.inputs.length?1:0)+(af[i-1]===bf[j-1]?1:0)+(af[i+1]===bf[j+1]?1:0));
 if(!pairs)return {status:'not_assessed',reason:'Ordered alignment exceeds the 4 million cell limit. Narrow the graph scope; retrieval scores are still available.'};
 const rows=pairs.map(([i,j],order)=>{
  const x=i==null?null:a.nodes[i],y=j==null?null:b.nodes[j],differences=x&&y?fieldDiff(properties(x),properties(y)):[];
  return {order,query:x,candidate:y,basis:x&&y?'ordered_operator_family_hypothesis':null,status:!x?'candidate_only':!y?'query_only':differences.length?'changed':'same_recorded_fields',differences};
 });
 for(const r of rows){const other=r.differences.filter(d=>!/^(inputs|outputs)\.\d+\.(dtype|quantization)(\.|$)/.test(d.field));r.change_category=!r.query||!r.candidate?'unpaired':!r.differences.length?'same':!other.length?'precision':other.every(d=>d.field==='attributes.fused_activation')?'activation':'structure';}
 const paired=rows.filter(r=>r.query&&r.candidate),mapping=new Map(paired.map(r=>[r.query.id,r.candidate.id]));
 const edges=g=>{const producer=new Map(g.nodes.flatMap(n=>n.outputs.map((t,p)=>[t.tensor,[n.id,p]])));return g.nodes.flatMap(n=>n.inputs.flatMap((t,p)=>producer.has(t.tensor)?[{from:producer.get(t.tensor)[0],output:producer.get(t.tensor)[1],to:n.id,input:p}]:[]));};
 const ae=edges(a),be=edges(b),bk=new Set(be.map(e=>JSON.stringify([e.from,e.output,e.to,e.input])));
 const shared=ae.filter(e=>bk.has(JSON.stringify([mapping.get(e.from),e.output,mapping.get(e.to),e.input]))).length;
 // Tensor pairing follows corresponding ports. Conflicting aliases are withheld,
 // even when a greedy pairing would make the coverage look better.
 const proposals=new Map(),reverse=new Map(),allA=new Map(),allB=new Map();
 for(const [g,all]of [[a,allA],[b,allB]])for(const n of g.nodes)for(const t of [...n.inputs,...n.outputs])if(t.tensor)all.set(t.tensor,t);
 for(const row of paired)for(const direction of ['inputs','outputs']){
  const x=row.query[direction],y=row.candidate[direction];if(x.length!==y.length)continue;
  x.forEach((t,k)=>{const u=y[k];if(!t.tensor||!u.tensor||Boolean(t.initializer)!==Boolean(u.initializer))return;
   if(!proposals.has(t.tensor))proposals.set(t.tensor,new Map());proposals.get(t.tensor).set(u.tensor,{query:t,candidate:u,operator:family(row.query),query_node:row.query.id,candidate_node:row.candidate.id,port:direction+' '+k});
   if(!reverse.has(u.tensor))reverse.set(u.tensor,new Set());reverse.get(u.tensor).add(t.tensor);
  });
 }
 const tensors=[],usedA=new Set(),usedB=new Set();
 for(const [id,options]of proposals){if(options.size!==1)continue;const [other,t]=options.entries().next().value;if(reverse.get(other).size!==1)continue;usedA.add(id);usedB.add(other);
  const shapeEqual=concrete(t.query.shape)&&concrete(t.candidate.shape)&&same(t.query.shape,t.candidate.shape);
  tensors.push({...t,basis:'aligned_operator_port_hypothesis',status:!shapeEqual?'shape_changed_or_unknown':t.query.dtype!==t.candidate.dtype?'dtype_changed':!same(t.query.quantization,t.candidate.quantization)?'quantization_changed':'same_recorded_fields'});
 }
 for(const [all,used,side]of [[allA,usedA,'query'],[allB,usedB,'candidate']])for(const [id,t]of all)if(!used.has(id))tensors.push({[side]:t,status:side+'_unpaired',basis:null});
 return {method:'deepbom.ordered_graph_diff.v1',status:'assessed',rows,tensors,edges:{query:ae,candidate:be,shared},normalization:{query:a.transformations,candidate:b.transformations},coverage:{paired:paired.length,query:a.nodes.length,candidate:b.nodes.length,changed:paired.filter(r=>r.status==='changed').length,query_only:rows.filter(r=>!r.candidate).length,candidate_only:rows.filter(r=>!r.query).length,paired_tensors:usedA.size,query_tensors:allA.size,candidate_tensors:allB.size},boundary:'Proposed one-to-one locations use operator family and serialized order, with output shapes and adjacent operators as tie-breakers. Repeated blocks can have alternative alignments. Edges and field differences are recorded for review. Normalized adapters remain in the ledger. This is not a numeric weight mapping or a proof of equal computation; no inferred activation is asserted.'};
}

// Parameter binding starts at recorded graph inputs, not at a sequence offset.
// Every activation port must already be bound; duplicate branches and shared
// constants with inconsistent consumers are withheld. Storage and fused
// activation changes remain observations, never evidence of equal computation.
export function anchoredParameterPairs(a,b){
 const result=new Map();
 if(!a||!b||a.format!==b.format||a.inputs.length!==b.inputs.length||a.nested_scopes?.length||b.nested_scopes?.length)return result;
 const tensors=g=>new Map(g.nodes.flatMap(n=>[...n.inputs,...n.outputs].map(t=>[t.tensor,t]))),at=tensors(a),bt=tensors(b),bound=new Map(),pairs=[];
 const equalShape=(x,y)=>x&&y&&concrete(x.shape)&&concrete(y.shape)&&same(x.shape,y.shape);
 for(let i=0;i<a.inputs.length;i++)if(equalShape(at.get(a.inputs[i]),bt.get(b.inputs[i])))bound.set(b.inputs[i],a.inputs[i]);else return result;
 const signature=(n,side)=>{
  if(n.unexpanded_function||!n.inputs.some(t=>!t.initializer)||n.inputs.some(t=>!concrete(t.shape))||n.outputs.some(t=>!concrete(t.shape)))return null;
  const attrs=a.format==='tflite'?{spatial:n.attributes?.spatial,axis:n.attributes?.axis}:n.attributes;
  return canonicalJson([n.op,n.domain,attrs,n.inputs.map(t=>[t.initializer?null:side?bound.get(t.tensor):t.tensor,t.shape,!!t.initializer]),n.outputs.map(t=>t.shape)]);
 };
 const frontier=g=>{
  const consumers=new Map(),needs=new Map(),ready=[],groups=new Map();
  for(const n of g.nodes){const refs=new Set(n.inputs.filter(t=>!t.initializer).map(t=>t.tensor));needs.set(n.id,refs.size);for(const id of refs)consumers.set(id,[...(consumers.get(id)||[]),n]);}
  const release=id=>{for(const n of consumers.get(id)||[]){const count=needs.get(n.id)-1;needs.set(n.id,count);if(!count)ready.push(n);}};
  return {ready,groups,release};
 };
 const left=frontier(a),right=frontier(b);for(const [y,x]of bound){left.release(x);right.release(y);}
 while(left.ready.length||right.ready.length){
  const keys=new Set();for(const [state,side]of [[left,false],[right,true]])for(const n of state.ready.splice(0)){const k=signature(n,side);if(k!==null){state.groups.set(k,[...(state.groups.get(k)||[]),n]);keys.add(k);}}
  for(const k of keys){const xs=left.groups.get(k),ys=right.groups.get(k);if(xs?.length!==1||ys?.length!==1)continue;const x=xs[0],y=ys[0];
   left.groups.delete(k);right.groups.delete(k);pairs.push([x,y]);y.outputs.forEach((t,p)=>{bound.set(t.tensor,x.outputs[p].tensor);left.release(x.outputs[p].tensor);right.release(t.tensor);});
  }
 }
 const proposals=new Map(),reverse=new Map(),uses=g=>{const m=new Map();for(const n of g.nodes)for(const [p,t]of n.inputs.entries())if(t.initializer)m.set(t.tensor,[...(m.get(t.tensor)||[]),[n.id,p]]);return m;},au=uses(a),bu=uses(b),nodes=new Map(pairs.map(([x,y])=>[y.id,x.id]));
 for(const [x,y]of pairs)y.inputs.forEach((t,p)=>{if(!t.initializer)return;const u=x.inputs[p];if(!proposals.has(t.tensor))proposals.set(t.tensor,new Set());proposals.get(t.tensor).add(u.tensor);if(!reverse.has(u.tensor))reverse.set(u.tensor,new Set());reverse.get(u.tensor).add(t.tensor);});
 for(const [id,options]of proposals){if(options.size!==1)continue;const other=[...options][0],left=au.get(other),right=bu.get(id);if(reverse.get(other).size!==1||left.length!==right.length)continue;
  if(right.every(([n,p])=>left.some(([m,q])=>nodes.get(n)===m&&p===q)))result.set(id,other);
 }
 return result;
}
