"""Independent public ResNet50 MAC oracle. Run with uv run --with onnx==1.23.2.

Usage: python scripts/check-public-onnx-macs.py /path/to/resnet50-v1-12.onnx
Only nominal Conv/Gemm/MatMul contractions are counted, under explicit N=1.
The pinned receipt identifies the exact file; no model inference is performed.
"""
import hashlib
import json
import math
import sys
from pathlib import Path
import onnx

receipt = json.loads(Path('corpus/external-review/resnet50-mac-validation.v1.json').read_text())
artifact = Path(sys.argv[1])
assert hashlib.sha256(artifact.read_bytes()).hexdigest() == receipt['sha256'], 'Artifact SHA-256 mismatch'
model = onnx.load(artifact)
for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
    for dim in value.type.tensor_type.shape.dim:
        if dim.dim_param == 'N':
            dim.dim_value = 1
model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in [*model.graph.input, *model.graph.output, *model.graph.value_info]}
shapes.update({v.name: list(v.dims) for v in model.graph.initializer})
rows = []
for index, node in enumerate(model.graph.node):
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if node.op_type == 'Conv':
        macs = math.prod(shapes[node.output[0]]) * math.prod(shapes[node.input[1]][1:])
    elif node.op_type == 'Gemm':
        macs = math.prod(shapes[node.output[0]]) * shapes[node.input[0]][0 if attrs.get('transA', 0) else 1]
    elif node.op_type == 'MatMul':
        macs = math.prod(shapes[node.output[0]]) * shapes[node.input[0]][-1]
    else:
        continue
    assert macs > 0, (index, node.name)
    rows.append({'index': index, 'name': node.name, 'op': node.op_type,
                 'output_shape': shapes[node.output[0]], 'macs': macs})
assert rows == receipt['operators'], 'Independent per-operator ledger disagrees with the receipt'
assert str(sum(r['macs'] for r in rows)) == receipt['total_macs_decimal']
print(f"Independent ONNX oracle: {len(rows)} contractions; {receipt['total_macs_decimal']} MACs at 1x3x224x224; pinned file and receipt match.")
