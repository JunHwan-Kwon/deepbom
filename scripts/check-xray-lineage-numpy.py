"""Independent replay for the public X-ray conversion fixture; no inference."""
import argparse,gzip,json,pathlib,hashlib
import numpy as np
import onnx
from onnx import numpy_helper,helper
p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);p.add_argument('--receipt',required=True);args=p.parse_args()
def load(path):
 raw=pathlib.Path(path).read_bytes()
 return json.loads(gzip.decompress(raw) if path.endswith('.gz') else raw)
r=load(args.receipt)
assert r['hypothesis']['method']=='nearest_even_fp32' and r['hypothesis']['bias_method']=='nearest_even'
for key,path in [('baseline',args.baseline),('candidate',args.candidate)]:assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()==r[key]['sha256']
a=onnx.load(args.baseline);b=onnx.load(args.candidate)
left={t.name:numpy_helper.to_array(t) for t in a.graph.initializer};right={t.name:numpy_helper.to_array(t) for t in b.graph.initializer};contracts={}
for op in b.graph.node:
 attrs={x.name:helper.get_attribute_value(x) for x in op.attribute}
 if op.op_type=='DequantizeLinear' and not op.domain and op.input[0] in right:
  scale=right[op.input[1]];zero=right[op.input[2]] if len(op.input)>2 and op.input[2] else np.zeros_like(scale);contracts[op.input[0]]=(scale,zero,attrs.get('axis',1))
 if (op.op_type=='QLinearConv' and not op.domain) or (op.op_type=='QGemm' and op.domain=='com.microsoft'):
  axis=0 if op.op_type=='QLinearConv' or attrs.get('transB',0) else 1
  contracts[op.input[3]]=(right[op.input[4]],right[op.input[5]],axis)
  port=8 if op.op_type=='QLinearConv' else 6
  if len(op.input)>port and op.input[port] in right:
   scale=np.float32(right[op.input[1]]*right[op.input[4]])
   contracts[op.input[port]]=(scale,np.zeros_like(scale),right[op.input[port]].ndim-1)
count=0;values=0
for row in r['tensors']:
 x=left[row['baseline']];y=right[row['candidate']];values+=x.size
 assert not row.get('transformation'),'This independent fixture replay intentionally excludes transformed references.'
 if row.get('quantization'):
  scale,zero,axis=contracts[row['candidate']]
  if scale.size>1:
   shape=[1]*x.ndim;shape[axis]=scale.size;scale=scale.reshape(shape);zero=zero.reshape(shape) if zero.size>1 else zero
  dtype=np.float64 if row['parameter_role']=='bias' else np.float32
  expected=np.clip(np.rint(np.divide(x.astype(dtype),scale.astype(dtype),dtype=dtype)).astype(np.float64)+zero,np.iinfo(y.dtype).min,np.iinfo(y.dtype).max)
  mismatch=int(np.count_nonzero(expected!=y));assert mismatch==int(row['rounding_mismatch_count']),(row['candidate'],mismatch,row['rounding_mismatch_count'])
 else:assert np.array_equal(x,y),row['candidate']
 assert row['status']=='match',row['candidate'];count+=1
assert str(values)==r['coverage']['compared_values']
print(json.dumps({'status':'passed','independent_backend':'NumPy '+np.__version__+' / ONNX '+onnx.__version__,'all_paired_tensors':count,'values':values,'candidate':pathlib.Path(args.candidate).name,'model_execution':False}))
