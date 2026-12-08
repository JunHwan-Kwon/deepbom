"""Generate SafeTensors with hash-verified upstream QuantState serialization.

Requires torch and safetensors. Only the explicitly selected, reviewed producer
functions are loaded from pinned source; no artifact-supplied Python is run.
"""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Optional
import urllib.request
import torch
from safetensors.torch import save_file

COMMIT = 'e886fac725cc4740e7b730262634c524ff6f0e2e'
FILES = {
    'functional.py': ('58fd60cf59c0b0e6d65b1b3a6d2ed9fed34859c4a333753562df470998e4dea9', {'QuantState', 'get_4bit_type'}),
    'utils.py': ('1b5a196e0200b74ee6f7eed2a4b051b488ec8a923c902a6d75f4d62b3f7a83d2', {'pack_dict_to_tensor', 'unpack_tensor_to_dict'}),
}
namespace = {'torch': torch, 'Tensor': torch.Tensor, 'Any': Any, 'Optional': Optional, 'json': json}
for filename in ['utils.py', 'functional.py']:
    expected, names = FILES[filename]
    source = urllib.request.urlopen(f'https://raw.githubusercontent.com/bitsandbytes-foundation/bitsandbytes/{COMMIT}/bitsandbytes/{filename}', timeout=30).read()
    assert hashlib.sha256(source).hexdigest() == expected, filename
    tree = ast.parse(source, filename)
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in selected} == names
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, 'exec'), namespace)

with tempfile.TemporaryDirectory(prefix='deepbom-bnb-source-') as temporary:
    files = []
    for kind in ['nf4', 'fp4']:
        for nested in [False, True]:
            for storage in [torch.uint8, torch.float16, torch.bfloat16, torch.float32]:
                # Every byte is a legal pair of 4-bit codes. The fixture verifies
                # serialization/packing, not quantization calibration or kernels.
                packed = torch.arange(32, dtype=torch.uint8).view(storage).reshape(-1, 1)
                state2 = namespace['QuantState'](absmax=torch.tensor([1.]), code=torch.linspace(-1, 1, 256), blocksize=256, dtype=torch.float32) if nested else None
                state = namespace['QuantState'](absmax=torch.tensor([64, 128], dtype=torch.uint8) if nested else torch.tensor([1., 2.]),
                    shape=torch.Size([2, 32]), code=namespace['get_4bit_type'](kind, device='cpu'), blocksize=32,
                    quant_type=kind, dtype=torch.float16, offset=torch.tensor(1.) if nested else None, state2=state2)
                serialized = state.as_dict(packed=True)
                reconstructed = namespace['QuantState'].from_dict(dict(serialized), torch.device('cpu'))
                assert reconstructed == state
                tensors = {'projection.weight': packed, **{'projection.weight.' + k: v for k, v in serialized.items()}}
                path = Path(temporary) / f'{kind}-{nested}-{str(storage).split(".")[-1]}.safetensors'
                save_file(tensors, str(path)); files.append(str(path))
    subprocess.run(['node', 'scripts/check-bitsandbytes-quantization.mjs', *files], check=True)
print('16 upstream QuantState round-trips and official SafeTensors-writer files passed; source hashes verified.')
