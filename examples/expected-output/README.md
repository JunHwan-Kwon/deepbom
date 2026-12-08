# Expected Output Contract

This directory contains a small, hash-pinned public artifact contract for the
first CLI run. It is a regression fixture for exact artifact bytes, not a model
quality or runtime-performance claim.

Run:

```console
npx deepbom audit web/samples/gpu_partition_probe.onnx
npm run check:expected-output
```

Interpretation:

- `0` means an applicable, assessed count is exactly zero.
- `NOT_ASSESSABLE` means required evidence is absent or incomplete.
- `NOT_APPLICABLE` means the metric does not apply to that artifact or format.
- A finding is a review signal under its stated evidence class and boundary. It
  does not automatically establish model failure, task-accuracy loss, clinical
  invalidity, or release failure.

The artifact is the deterministic GPU partition probe documented in
`web/samples/README.md`. Its intermediate shapes are serialized, so graph and
MAC conservation are reproducible without executing an inference runtime.

The envelope fingerprint pins `envelope_provenance_version` (1.99.2). The
check verifies the current package version and the emitted envelope hash
separately, then normalizes only that version for the pinned comparison.
This prevents release-version changes from hiding regressions in evidence facts.

The current envelope also preserves source metadata properties and serialized ONNX
declarations. Their expected values are pinned to the synthetic generator. The
check validates both the new complete-envelope fingerprint and the original
fingerprint after removing only those documented additions. The Conv arithmetic
is independently calculated as `1 * 4 * 8 * 8 * 3 * 3 * 3 = 6912` MACs. A new
fingerprint alone is not accepted as proof that the original evidence survived.
