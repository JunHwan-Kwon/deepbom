"""Extend the public DEEPBOM teaching fixture with a real Q/DQ descendant.
This is not a pretrained-model genealogy or a clinical benchmark.
"""
from pathlib import Path
import hashlib,json
import onnx,numpy as np
from onnx import numpy_helper,helper
root=Path('web/samples/model-changes');m=onnx.load(str(root/'fine-tuned.onnx'));nodes=[]
for t in list(m.graph.initializer):
 if len(t.dims)!=2: continue
 values=numpy_helper.to_array(t);scale=np.float32(np.max(np.abs(values))/127);q=np.clip(np.rint(values/scale),-127,127).astype(np.int8);name=t.name;m.graph.initializer.remove(t)
 m.graph.initializer.extend([numpy_helper.from_array(q,name+'.codes'),numpy_helper.from_array(np.array(scale),name+'.scale'),numpy_helper.from_array(np.array(0,dtype=np.int8),name+'.zero')])
 nodes.append(helper.make_node('DequantizeLinear',[name+'.codes',name+'.scale',name+'.zero'],[name],name=name+'.dequantize'))
nodes+=list(m.graph.node);del m.graph.node[:];m.graph.node.extend(nodes);onnx.checker.check_model(m)
out=Path('web/lineage/example/fine-tuned-int8.onnx');onnx.save(m,str(out))
Path('web/lineage/example/source.json').write_text(json.dumps({'schema':'deepbom.authored_lineage_example.v1','origin':'DEEPBOM-authored Apache-2.0 synthetic teaching models; not pretrained or clinical','generator':'scripts/generate-lineage-demo.py','source_manifest':'/web/samples/model-changes/manifest.json','file':out.name,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'onnx_version':onnx.__version__,'transformation':'Symmetric INT8 Q/DQ of matrix parameters with FP32 nearest-even division; biases remain FP32'},indent=2)+'\n')
