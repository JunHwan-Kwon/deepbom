// Resolution follows explicit spatial operator conventions and shape-preserving edges.
// Unknown layouts (including custom ops/transposes) retain full shapes instead.
export function overviewResolutionGroups(graph, format) {
 const incoming=new Map(),known=new Map(),groups=[];
 for(const edge of graph.edges||[]){if(!incoming.has(edge.to))incoming.set(edge.to,[]);incoming.get(edge.to).push(edge.from);}
 for(const node of graph.nodes){
  const op=node.op,name=String(op.name||'').replaceAll('_','').toUpperCase(),shapes=Array.isArray(op.output_shapes)?op.output_shapes:[],shape=shapes.length===1?shapes[0]:null;
  let layout=null;
  const standard=format==='tflite'||format==='onnx'&&['','onnx','ai.onnx'].includes(op.domain||'');
  if(Array.isArray(shape)&&shape.length===4&&standard){
   if(format==='tflite'&&/^(CONV2D|DEPTHWISECONV2D|AVERAGEPOOL2D|MAXPOOL2D)$/.test(name))layout='NHWC';
   if(format==='onnx'&&['','onnx','ai.onnx'].includes(op.domain||'')&&/^(CONV|QLINEARCONV|CONVINTEGER|CONVTRANSPOSE|AVERAGEPOOL|MAXPOOL|GLOBALAVERAGEPOOL|GLOBALMAXPOOL)$/.test(name))layout='NCHW';
   if(!layout&&/^(ADD|SUB|MUL|DIV|RELU6?|CLIP|SIGMOID|LOGISTIC|TANH|HARDSWISH|CAST|QUANTIZE(LINEAR)?|DEQUANTIZE(LINEAR)?|BATCHNORMALIZATION|IDENTITY)$/.test(name)){
    const sources=(incoming.get(op.index)||[]).map(i=>known.get(i)).filter(Boolean),layouts=new Set(sources.map(s=>s.layout));
    if(layouts.size===1){const candidate=sources[0].layout,axes=candidate==='NHWC'?[1,2]:[2,3];if(sources.every(s=>axes.every(a=>s.shape[a]===shape[a])))layout=candidate;}
   }
  }
  const axes=layout==='NHWC'?[1,2]:[2,3],spatial=layout&&axes.every(a=>Number.isSafeInteger(shape[a])&&shape[a]>0);
  if(spatial)known.set(op.index,{layout,shape});
  const key=spatial?`${layout}:${axes.map(a=>shape[a]).join('x')}`:JSON.stringify(shapes);
  const title=spatial?`Output resolution ${axes.map(a=>shape[a]).join(' × ')}`:shapes.length?`Output shape ${shapes.map(s=>(Array.isArray(s)?s.map(v=>v??'?').join(' × '):'?')).join('; ')}`:'Output shape unavailable';
  const previous=groups.at(-1);
  if(previous?.key===key)previous.nodes.push(node);else groups.push({key,title,layout:spatial?layout:null,nodes:[node]});
 }
 return groups;
}
