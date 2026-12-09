import copy,json,hashlib,time,sys
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper,helper
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
source=Path(sys.argv[1])
assert hashlib.sha256(source.read_bytes()).hexdigest()=='3f03fdef724b22947eed826f1eef1dc5c34151bb4c37d634f1db89dfa2dd1526','Pinned ResNet50 source mismatch'
model=onnx.load(str(source));original={x.name:numpy_helper.to_array(x) for x in model.graph.initializer}
weights={n.input[1] for n in model.graph.node if n.op_type in ('Conv','Gemm','MatMul') and len(n.input)>1 and n.input[1] in original}
rows=[];replacements={};added=[]
for name in sorted(weights):
 a=original[name]
 if a.dtype!=np.float32:continue
 shape=[a.shape[0]]+[1]*(a.ndim-1)
 scales=(np.max(np.abs(a).astype(np.float64),axis=tuple(range(1,a.ndim)))/127).astype(np.float32)
 scales=np.maximum(scales,np.finfo(np.float32).tiny)
 q=np.clip(np.rint(a.astype(np.float64)/scales.astype(np.float64).reshape(shape)),-128,127).astype(np.int8)
 err=np.abs(a.astype(np.float64)-q.astype(np.float64)*scales.astype(np.float64).reshape(shape))
 assert np.all(err<=scales.astype(np.float64).reshape(shape)/2)
 qname=name+'_quantized';sname=name+'_lineage_scale';zname=name+'_lineage_zero';dqname=name+'_lineage_dequantized'
 replacements[name]=(qname,dqname)
 added.extend([numpy_helper.from_array(q,qname),numpy_helper.from_array(scales,sname),numpy_helper.from_array(np.zeros_like(scales,dtype=np.int8),zname)])
 rows.append({'name':name,'values':int(a.size),'maximum_error_steps':float(np.max(err/scales.astype(np.float64).reshape(shape)))})
 nodes=[]
for name,(qname,dqname) in replacements.items(): nodes.append(helper.make_node('DequantizeLinear',[qname,name+'_lineage_scale',name+'_lineage_zero'],[dqname],name=name+'_lineage_dq',axis=0))
for node in model.graph.node:
 n=copy.deepcopy(node)
 for i,x in enumerate(n.input):
  if x in replacements:n.input[i]=replacements[x][1]
 nodes.append(n)
retained=[copy.deepcopy(t) for t in model.graph.initializer if t.name not in replacements]
del model.graph.node[:];model.graph.node.extend(nodes)
del model.graph.initializer[:];model.graph.initializer.extend(retained+added)
for imp in model.opset_import:
 if imp.domain=='':imp.version=max(imp.version,13)
onnx.checker.check_model(model)
onnx.save(model,str(out/'resnet50-derived-int8.onnx'))
mut=copy.deepcopy(model)
for t in mut.graph.initializer:
 if t.name==next(iter(replacements.values()))[0]:
  a=numpy_helper.to_array(t).copy();flat=a.reshape(-1);i=int(np.flatnonzero((flat>-125)&(flat<125))[0]);flat[i]+=2;t.CopyFrom(numpy_helper.from_array(a,t.name));mutated={'tensor':t.name,'index':i};break
onnx.save(mut,str(out/'resnet50-mutated-int8.onnx'))
receipt={'schema':'deepbom.lineage_independent_fixture.v1','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'derived_sha256':hashlib.sha256((out/'resnet50-derived-int8.onnx').read_bytes()).hexdigest(),'conversion':'Per-output-channel INT8, nearest-even on binary64 ratios of original FP32 values and FP32 scales; no inference or calibration execution. Synthetic derived test artifact, not a publisher release.','quantized_tensors':len(rows),'quantized_values':sum(r['values'] for r in rows),'operators':rows,'mutation':mutated,'onnx_version':onnx.__version__}
(out/'public-resnet-oracle.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='operators'}))
