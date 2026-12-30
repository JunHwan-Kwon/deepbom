# Verify model delivery controls

Record an independently approved full SHA-256 for every release member. A manifest exported by `deepbom review --format release-manifest` is a candidate list for review: it is unsigned and does not authorize deployment. Resolve incomplete or missing external members before approval. Sign the approved record with your organization's identity using the [OCI integration](../oci/README.md); maintainer release keys do not sign user records.

Generate local copies to test your application's integrity gate:

```sh
python integrations/integrity/make-tamper-fixtures.py model.onnx --byte-offset 128 --output-dir ./integrity-cases
deepbom audit ./integrity-cases/unchanged.onnx --expected-sha256 APPROVED_FULL_SHA256 --summary
deepbom audit ./integrity-cases/one-bit-change.onnx --expected-sha256 APPROVED_FULL_SHA256 --summary
deepbom audit ./integrity-cases/truncated.onnx --expected-sha256 APPROVED_FULL_SHA256 --summary
```

The changed copies must fail identity verification before use. Run the same acceptance cases against the actual product loader, including missing/replaced external members in a disposable test package. Retain product version, expected identity, observed exit/rejection and reviewer approval. Do not deploy the mutated copies. No code or inference is executed by the fixture generator.

Use `node scripts/check-parser-mutations.mjs --output /tmp/parser-corpus` to generate a small deterministic malformed-input corpus and test DEEPBOM's bounded rejection paths. This is a regression probe, not a coverage-guided fuzzing campaign, product-runtime test or assurance of no vulnerabilities. Outputs contain copies of supplied repository examples; retain their original license/source records when redistributing.
