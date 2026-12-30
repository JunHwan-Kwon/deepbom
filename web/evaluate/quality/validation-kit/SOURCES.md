# Synthetic comparison example

Created by DEEPBOM; Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0).
A 2×2 MatMul, not a trained model or clinical example. No inference was performed.
FP32 weights [-0.5, 0.25, 0.5, 1]; INT8 codes [-4, 2, 4, 8], scale 0.125, zero point 0.
Exact stored values agree under nearest-even with the recorded scale; the reference-range hypothesis is not applicable to this serialized scale.
It returns incomplete (exit 3), with an unassessed tensor and reason
`reference_range_scale_does_not_round_to_serialized_scale`, not a numerical mismatch.
ONNX opset 13. Generated with scripts/onnx-proto-fixture.mjs.

fp32.onnx SHA-256: ab659d796a1a0e7a4d8a32a100856b5aad18fe532040783f7b877905533a1789
int8.onnx SHA-256: 2cc364389dbdce48a5577677d946f3a06481299a97cbdadc9dc37cd821130161

Additional change fixtures are copied without modification from web/samples/model-changes. Their generation, seed, framework versions and synthetic training procedure are recorded in that directory’s manifest.json. They are not pretrained or clinical models.
