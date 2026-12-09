"""Independent NumPy/ONNX replay of public FP32 conversion contracts; no inference."""
import argparse,gzip,json,pathlib
import numpy as np
import onnx
from onnx import numpy_helper
p=argparse.ArgumentParser();p.add_argument('--cache-dir',required=True);p.add_argument('--index',required=True);a=p.parse_args();index_path=pathlib.Path(a.index);index=json.loads(index_path.read_text());count=0
for pair in index['pairs']:
 if pair['method']!='nearest_even_fp32':continue
 receipt=json.loads(gzip.decompress((index_path.parent/pair['file']).read_bytes()))
 base=onnx.load(pathlib.Path(a.cache_dir)/pair['parent']['local_name']);candidate=onnx.load(pathlib.Path(a.cache_dir)/pair['child']['local_name'])
 left={t.name:numpy_helper.to_array(t) for t in base.graph.initializer};right={t.name:numpy_helper.to_array(t) for t in candidate.graph.initializer};ops={n.name:n for n in base.graph.node}
 for row in receipt['tensors']:
  q=row.get('quantization');transform=row.get('transformation') or {}
  if not q or row.get('compared_value_count') is None:continue
  name=row['baseline'];x=left.get(name)
  if transform.get('kind')=='gemm_transB_to_matmul':x=x.T
  elif transform.get('kind')=='conv_batchnorm_fold':
   gamma,beta,mean,variance=[left[n] for n in transform['parameters']];factor=np.float32(gamma/np.sqrt(np.float32(variance+np.float32(transform['epsilon']))));conv=ops[transform['conv']];bias=left[conv.input[2]] if len(conv.input)>2 and conv.input[2] else np.zeros_like(mean)
   if row['parameter_role']=='bias':x=np.float32(np.float32(np.float32(bias-mean)*factor)+beta)
   else:x=np.float32(x*factor.reshape((-1,)+(1,)*(x.ndim-1)))
  scales=np.asarray(q['scales'],dtype=np.float32);zero=np.asarray(q['zero_points'],dtype=np.float64)
  if len(scales)>1:
   shape=[1]*x.ndim;shape[q['axis']]=len(scales);scales=scales.reshape(shape);zero=zero.reshape(shape)
  expected=np.clip(np.rint(np.divide(np.asarray(x,dtype=np.float32),scales,dtype=np.float32)).astype(np.float64)+zero,*q['range'])
  mismatches=int(np.count_nonzero(expected!=right[row['candidate']]))
  assert mismatches==int(row['rounding_mismatch_count']),(pair['id'],name,mismatches,row['rounding_mismatch_count'])
  xv=x.astype(np.float64).reshape(-1);yv=((right[row['candidate']].astype(np.float64)-zero)*scales.astype(np.float64)).reshape(-1);norm=np.linalg.norm(xv)*np.linalg.norm(yv)
  if norm and row['numerical_similarity']['cosine'] is not None:assert abs(float(np.dot(xv,yv)/norm)-row['numerical_similarity']['cosine'])<1e-12,(pair['id'],name,'cosine')
  count+=1
print(json.dumps({'status':'passed','independent_backend':'NumPy '+np.__version__+' / ONNX '+onnx.__version__,'fully_compared_quantized_tensors':count,'model_execution':False}))
