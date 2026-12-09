"""Independent public X-ray conversion fixture; not the user's original artifact.
Creates ONNX models with synthetic calibration, which executes the model.
Lineage comparison itself remains static. Use the pinned versions in the receipt.
"""
import pathlib,json,hashlib,importlib.metadata,time
import torch,numpy as np,onnx,onnxruntime as ort
import torchxrayvision as xrv
from onnxruntime.quantization import quantize_static,QuantFormat,QuantType,CalibrationDataReader
import argparse,urllib.request
parser=argparse.ArgumentParser();parser.add_argument('--work-dir',required=True);args=parser.parse_args()
root=pathlib.Path(args.work_dir).resolve();root.mkdir(parents=True,exist_ok=True)
if any((root/n).exists() for n in ['xray-fp32.onnx','xray-qdq.onnx','xray-qlinear.onnx']):raise RuntimeError('Use a new output directory; conversion artifacts are never overwritten.')
weight_path=root/'xray-weights.pt'
if not weight_path.exists():urllib.request.urlretrieve('https://github.com/mlmed/torchxrayvision/releases/download/v1/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt',weight_path)
if hashlib.sha256(weight_path.read_bytes()).hexdigest()!='56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899':raise RuntimeError('Pinned public weight digest mismatch')
torch.set_num_threads(2)
m=xrv.models.DenseNet(weights=None).eval()
allowed=[xrv.models.DenseNet,xrv.models._DenseBlock,xrv.models._DenseLayer,xrv.models._Transition,torch.nn.Sequential,torch.nn.Conv2d,torch.nn.BatchNorm2d,torch.nn.ReLU,torch.nn.MaxPool2d,torch.nn.AvgPool2d,torch.nn.Linear,set]
# Legacy torch serialization has module persistent IDs unsupported by the new
# weights-only loader. Resolve globals only from the reviewed torch allowlist
# plus the fixed, installed architecture classes above; never import names
# requested by the checkpoint.
import pickle,types
from torch._weights_only_unpickler import _get_allowed_globals
safe=dict(_get_allowed_globals());safe.update({c.__module__+'.'+c.__name__:c for c in allowed});safe['__builtin__.set']=set
class RestrictedUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  key=module+'.'+name
  if key not in safe:raise pickle.UnpicklingError('Unreviewed checkpoint global: '+key)
  return safe[key]
restricted=types.ModuleType('restricted_weights')
restricted.Unpickler=RestrictedUnpickler
restricted.load=lambda f,**kw:RestrictedUnpickler(f,**kw).load()
state=torch.load(root/'xray-weights.pt',map_location='cpu',weights_only=False,pickle_module=restricted)
m.load_state_dict(state.state_dict() if isinstance(state,torch.nn.Module) else state)
class RawClassifier(torch.nn.Module):
 def __init__(self,m):super().__init__();self.features=m.features;self.classifier=m.classifier
 def forward(self,x):return self.classifier(torch.nn.functional.adaptive_avg_pool2d(torch.relu(self.features(x)),(1,1)).flatten(1))
fp=root/'xray-fp32.onnx'
if not fp.exists():torch.onnx.export(RawClassifier(m).eval(),torch.zeros(1,1,224,224),fp,input_names=['input'],output_names=['logits'],opset_version=13,dynamo=False,do_constant_folding=True)
class Data(CalibrationDataReader):
 def __init__(self):self.i=0;self.rng=np.random.default_rng(282)
 def get_next(self):
  if self.i>=2:return None
  self.i+=1;return {'input':self.rng.uniform(-1024,1024,(1,1,224,224)).astype(np.float32)}
for label,fmt in [('qdq',QuantFormat.QDQ),('qlinear',QuantFormat.QOperator)]:
 out=root/f'xray-{label}.onnx'
 if not out.exists():quantize_static(str(fp),str(out),Data(),quant_format=fmt,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True)
 model=onnx.load(out);print(label,{n:sum(x.op_type==n for x in model.graph.node) for n in ['Conv','QLinearConv','BatchNormalization','DequantizeLinear']},flush=True)
manifest={'schema':'deepbom.external_review_reproduction.v1','source_url':'https://github.com/mlmed/torchxrayvision/releases/download/v1/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt','not_same_as_user_artifact':True,'purpose':'Independent public-weight conversion reproduction; deterministic synthetic calibration, no task accuracy claim','conversion_executes_model':True,'calibration':{'seed':282,'samples':2,'post_preprocessing_range':[-1024,1024]},'versions':{n:importlib.metadata.version(n) for n in ['torch','torchxrayvision','onnx','onnxruntime','numpy']},'artifacts':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [root/'xray-weights.pt',fp,root/'xray-qdq.onnx',root/'xray-qlinear.onnx']}}
(root/'xray-reproduction.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
