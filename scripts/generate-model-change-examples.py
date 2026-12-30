"""Small, fully reproducible teaching artifacts; not pretrained public benchmarks.
Run in a test environment with torch, onnx, safetensors, numpy and tensorflow.
No downloaded model, dataset, patient data, or user file is used.
"""
import copy, hashlib, json, os
from pathlib import Path
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
import numpy as np
import torch
import onnx
from onnx import helper, numpy_helper
from safetensors.torch import save_file
import tensorflow as tf
root = Path('web/samples/model-changes'); root.mkdir(parents=True, exist_ok=True)
torch.manual_seed(142); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
x = torch.linspace(-1, 1, 48).reshape(16, 3)
y = torch.stack((x[:, 0] + x[:, 1] * .2, x[:, 2] * .4), 1)
base = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
def train(model, target, steps):
    optimizer = torch.optim.SGD(model.parameters(), lr=.05)
    for _ in range(steps):
        optimizer.zero_grad(); loss = (model(x)-target).square().mean(); loss.backward(); optimizer.step()
    return float(loss.detach())
loss = train(base, y, 80); base.eval()
updated = copy.deepcopy(base); updated_loss = train(updated, y + torch.tensor([.1, -.05]), 20); updated.eval()
def export(model, name, batch=1):
    torch.onnx.export(model, torch.zeros(batch, 3), str(root/name), input_names=['features'], output_names=['prediction'], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(root/name))
export(base, 'reference.onnx'); export(updated, 'fine-tuned.onnx'); export(base, 'batch-two.onnx', 2)
expanded = torch.nn.Sequential(copy.deepcopy(base[0]), torch.nn.ReLU(), torch.nn.Linear(4,4), torch.nn.ReLU(), copy.deepcopy(base[2]))
with torch.no_grad(): expanded[2].weight.copy_(torch.eye(4)); expanded[2].bias.zero_()
export(expanded.eval(), 'extra-layer.onnx')
save_file({k:v.detach().contiguous() for k,v in base.state_dict().items()}, str(root/'reference.safetensors'), metadata={'format':'pt','origin':'DEEPBOM deterministic synthetic regression demo'})
m = onnx.load(str(root/'reference.onnx')); qnodes=[]
for t in list(m.graph.initializer):
    if len(t.dims)!=2: continue
    values=numpy_helper.to_array(t); scale=np.float32(np.max(np.abs(values))/127); q=np.clip(np.rint(values/scale), -127,127).astype(np.int8)
    name=t.name; m.graph.initializer.remove(t)
    m.graph.initializer.extend([numpy_helper.from_array(q,name+'.codes'),numpy_helper.from_array(np.array(scale),name+'.scale'),numpy_helper.from_array(np.array(0,dtype=np.int8),name+'.zero')])
    qnodes.append(helper.make_node('DequantizeLinear',[name+'.codes',name+'.scale',name+'.zero'],[name],name=name+'.dequantize'))
nodes=list(m.graph.node); del m.graph.node[:];m.graph.node.extend(qnodes+nodes);onnx.checker.check_model(m);onnx.save(m,str(root/'int8.onnx'))
class Export(tf.Module):
    @tf.function(input_signature=[tf.TensorSpec([1,3],tf.float32,name='features')])
    def __call__(self, features):
        w=[v.detach().numpy() for v in base.parameters()]
        z=tf.nn.relu(tf.linalg.matmul(features,tf.constant(w[0]),transpose_b=True)+tf.constant(w[1]))
        return {'prediction':tf.linalg.matmul(z,tf.constant(w[2]),transpose_b=True)+tf.constant(w[3])}
module=Export();converter=tf.lite.TFLiteConverter.from_concrete_functions([module.__call__.get_concrete_function()],module)
(root/'reference.tflite').write_bytes(converter.convert())
files={p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(root.iterdir()) if p.suffix in ['.onnx','.safetensors','.tflite']}
examples=[
 {'id':'fine-tuned','title':'Fine-tuned update','reference':'reference.onnx','candidate':'fine-tuned.onnx','method':'fine_tune','allowed_change':'weights_only','description':'Twenty additional SGD steps on shifted synthetic regression targets. Same graph and interfaces; changed weight values. No task-quality verdict.'},
 {'id':'framework-export','title':'PyTorch → ONNX export','reference':'reference.safetensors','candidate':'reference.onnx','method':'unspecified','allowed_change':'preserve_interface_and_structure','description':'The same PyTorch state is saved as SafeTensors and exported to ONNX. SafeTensors has no serialized execution graph or interface; these comparisons remain pending.'},
 {'id':'cross-format','title':'ONNX / TFLite serialization','reference':'reference.onnx','candidate':'reference.tflite','method':'unspecified','allowed_change':'preserve_interface_and_structure','description':'Two independent framework exports using the same trained parameters. This is not evidence of an ONNX-to-TFLite converter history. Layout-dependent tensor matches remain explicitly unassessed.'},
 {'id':'structure','title':'An additional layer','reference':'reference.onnx','candidate':'extra-layer.onnx','method':'unspecified','allowed_change':'preserve_interface_and_structure','description':'An identity-initialized hidden linear layer and ReLU are inserted. Serialized structure changes; mathematical equivalence is not certified.'},
 {'id':'interface','title':'Input / output batch change','reference':'reference.onnx','candidate':'batch-two.onnx','method':'unspecified','allowed_change':'preserve_interface_and_structure','description':'The same parameters are exported with batch 2 instead of batch 1. Input and output contracts change.'},
 {'id':'fp32-int8','title':'FP32 → INT8','reference':'reference.onnx','candidate':'int8.onnx','method':'nearest_even_fp32','allowed_change':'any','description':'Matrix parameters use symmetric INT8 Q/DQ, FP32 division and nearest-even rounding. Biases remain FP32; this example is not full activation quantization.'},
]
manifest={'schema':'deepbom.comparison_examples.v1','license':'Apache-2.0','origin':'DEEPBOM-authored synthetic teaching models, not a clinical or pretrained benchmark','seed':142,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'frameworks':{'torch':torch.__version__,'onnx':onnx.__version__,'tensorflow':tf.__version__},'training':{'baseline_steps':80,'fine_tune_steps':20,'optimizer':'SGD','learning_rate':.05,'baseline_final_loss':loss,'updated_final_loss':updated_loss,'input':'linspace(-1,1,48).reshape(16,3)','targets':'[x0 + 0.2*x1, 0.4*x2]; fine-tune target offset [0.1,-0.05]'},'files':files,'examples':examples}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Generated',len(files),'artifacts;',sum(x['bytes'] for x in files.values()),'bytes;',len(examples),'comparison cases.')
