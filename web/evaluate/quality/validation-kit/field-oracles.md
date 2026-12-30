# Field acceptance and independent oracles

This is a plan template. No unexecuted oracle result is represented as a pass.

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
