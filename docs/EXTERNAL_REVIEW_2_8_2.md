# External review corrections: 2.8.2

The six reported items were investigated against real public model files and independent numerical replay. Numerical consistency refers to an explicit arithmetic recipe and the recorded paired values. It does not prove historical ancestry or calibration/task quality.

| Item | Root cause and result |
| --- | --- |
| Official MobileNet INT8 | Scale generation can use greater precision than the serialized FP32 scale. The explicit `symmetric_int8_range` recipe matches all 108 candidate tensors, including 53 kernels and 52 Conv biases. Original Clip endpoint constants remain outside candidate-value coverage; overall coverage stays incomplete. |
| Official MobileNet QDQ | `nearest_even_fp32` matches all 108 candidate tensors. Original Clip constants remain outside candidate coverage. |
| X-ray INT32 bias | The independently recreated QDQ has 62 BN biases with scale shape `[1]` and zero-point shape `[]`. Numerical comparison now works while retaining the schema caution. All 122 biases are assessed. QGemm fills the previously missing classifier binding. |
| ResNet50 | With explicit BatchNorm folding and `symmetric_int8_range`, all 108 tensors match. No arbitrary half-step tolerance was added. |
| Finding summary tamper | The generic finding namespace had been classified as declaration-only. Regenerated summary fields are now compared, including a test changing a nonzero `highSeverityCount` to zero. |
| Input range | Normal recreated X-ray loses 4.04045 intensity units (0.5031 quantization steps) at an endpoint: resolution warning, rc 0. Dividing the input scale by 1024 loses 1023.00395 units: mismatch, rc 2. Explicit caller clipping limits stay strict. |
| Web timing | Browser tests verify a staged estimate is replaced by measured wall time. ONNX probe: <1 s estimate, 654 ms measured. TFLite MobileNet: 10–30 s estimate, 19.0 s measured on this test browser. These are observations, not latency guarantees. |

The X-ray artifacts are newly reproduced from TorchXRayVision's public `densenet121-res224-all` weights, **not the unavailable files from the external reviewer**. The pinned source digest, software versions and synthetic calibration recipe are retained with the results. Conversion and calibration execute the model to prepare the fixtures; the lineage checks do not.

Both recreated X-ray formats match 121 weight tensors, 122 biases and 186 other initializers, covering 7,027,218 paired values. They use `--lineage-method nearest_even_fp32 --lineage-bias-method nearest_even`: weight and bias division have distinct precision. Modifying one weight by two integer codes identifies exactly one tensor; its residual is approximately 1.90157 steps.

Reproduce public conversions with `scripts/verify-public-conversion-pairs.mjs` and `scripts/check-public-lineage-numpy.py`. Recreate X-ray fixtures with `scripts/reproduce-xray-lineage.py`. The [lineage guide](WEIGHT_LINEAGE.md) specifies every arithmetic contract and coverage boundary. [Public official-model receipts](../evidence/search/conversion-pairs/2026-12-09-v4/index.json) and [X-ray reproduction evidence](../evidence/external-review/2026-12-09-2.8.2/index.json) preserve the results without redistributing model weights.
