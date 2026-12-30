# Field acceptance and independent oracles

This includes a plan template and a separately recorded execution example. No unexecuted oracle result is represented as a pass.

| Field | Expected relationship | Independent check | Record |
| --- | --- | --- | --- |
| File SHA-256 / bytes | Exact bytes and digest match | Python hashlib / file size | Version, file hash, observed result |
| ONNX names, shape, dtype, opsets | Exact serialized values; preserve symbols | onnx library on the same file | Field paths and exceptions |
| TFLite graph / quantization | Same serialized operators, scales, zero points | Official schema bindings / LiteRT | Per-subgraph fields |
| SafeTensors inventory | Same names, shape, dtype, offsets | safetensors | Header and payload scope |
| GGUF inventory | Same metadata / tensor encoding | gguf-py | Version and supported encoding |
| Core ML / ExecuTorch | Same supported serialized fields | coremltools / ExecuTorch | Explicit unsupported fields |
| Numerical procedures / policy | Fixed positive, negative and pending expectations | Authored fixtures and independent arithmetic | Coverage and reason, not only exit code |

Run checks on representative organization artifacts. Runtime inference, safety, accuracy and bias require different evidence. Published corpus coverage is not a universal parser or tool-validation certificate.

## Executable authored-fixture checks

Install the versions in `oracle-requirements.txt` in an isolated Python 3.10+ environment before offline use. Then run:

```sh
python field-oracles.py --output results/field-oracles.json
# Or point at a checked-out CLI:
python field-oracles.py --cli /absolute/path/bin/deepbom.mjs --output results/field-oracles.json
```

Use a new output name for each execution. The runner rejects changed fixture hashes, invokes the installed CLI with bounded subprocess timeouts, performs static parsing without inference, and records independent package versions, engine self-test identity, expected/observed fields and IR pointers. It neither downloads models nor installs packages.

`example-field-oracles.json` records 7 authored ONNX/SafeTensors fixtures and 40 successful comparisons. This is supplier example evidence, not your installation result and not the full model library. Other formats, nested graphs, external data, symbolic interfaces and quantization parameters are explicitly outside this small runner. Add independently reviewed cases for your intended use.

API sources: [ONNX serialization](https://onnx.ai/onnx/api/serialization.html), [SafeTensors Python](https://huggingface.co/docs/safetensors/api/python). The file-hash oracle uses Python hashlib over the complete source bytes.
