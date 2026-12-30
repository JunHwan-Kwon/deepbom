# DEEPBOM model change evidence Action

A standalone composite Action for two model versions or a single artifact. Pins DEEPBOM 2.10.0. It executes no model code. `block` and `pending` fail the check; evidence is uploaded even when the gate fails. The artifact path is unique per invocation. No automatic library contribution occurs. CLI diff currently requires matching formats; cross-format exploration is available in the browser and is not represented as a passing CI scope check.

This directory is ready to be the root of a separate public Action repository. Marketplace listing requires the repository owner's developer agreement and release listing action. Do not run untrusted PR code with `pull_request_target`.

```yaml
permissions:
  contents: read
steps:
  - uses: actions/checkout@v4
  - uses: JunHwan-Kwon/deepbom/.github/actions/deepbom-audit@channels-v2.10.0
    with:
      artifact: models/candidate.onnx
      reference: models/reference.onnx
      change-policy: policies/weights-only.json
```

The example above uses the existing source-repository Action. For the standalone distribution, copy `action.yml` and `action.mjs` to a dedicated repository and pin its reviewed commit. Optional comments require `comment: 'true'`, an explicit `token`, and `pull-requests: write`; they are restricted to same-repository PRs. Every run adds a comment, so enable it only for review-relevant changes.

A passing scope check means the selected technical policy was satisfied within recorded coverage. It is not a clinical, regulatory, ancestry or model-quality approval. Use https://deepbom.org/receipts/ to review the evidence, and keep the complete full hashes.
