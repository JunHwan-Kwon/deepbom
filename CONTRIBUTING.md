# Contributing to DEEPBOM

DEEPBOM accepts focused changes to the public analyzer, evidence contracts,
documentation, fixtures, and validation tooling. Do not submit proprietary
models, patient data, credentials, raw production traces, or files whose
redistribution rights are unclear.

Read the [project maintenance procedure](docs/PROJECT_MAINTENANCE.md) for source
ownership, independent expected results, impact-based checks and delivery scope.
Use the repository's bug, coverage and documentation forms to report a problem.

## Local development

Use Node.js 20 or newer and the committed dependency lockfile:

```console
ONNXRUNTIME_NODE_INSTALL=skip npm ci
npm test
npm run build:web
npm run serve:dist
```

Open http://localhost:8788 after the build. The public checkout includes the
compiled core; Rust and wasm-pack are needed only to rebuild it with
`npm run build:wasm`. Hosted account services and optional private modules
are outside the public build.

`npm test` is the shared, browser-independent CLI, SDK, MCP and format
contract suite used by public PR CI. Use `npm test -- --list` to inspect its
scope. For a quick local pass, use `npm run check:smoke`; the full suite
remains the PR gate. Browser and large-corpus checks remain explicit.

## Before opening a change

1. Reproduce the behavior with a public or locally generated minimal artifact.
2. Record the artifact format, exact SHA-256, command, DEEPBOM version, target
   or accelerator binding, and expected versus observed evidence state.
3. Preserve `0`, `NOT_ASSESSABLE`, and `NOT_APPLICABLE` as distinct values.
4. Do not convert source eligibility into observed runtime assignment or a
   static lower bound into a fit, latency, quality, or clinical claim.

## Validation

Use the smallest relevant check first. Documentation changes use
`npm run check:project` and `npm run check:cli-docs`; regenerate the inspection
reference with `npm run generate:inspection-reference` after relevant source
changes. For analyzer changes, add a failing regression and independently
established expected result. Before proposing an analyzer release-facing change, run:

```console
npm run check:version
npm run check:expected-output
npm run check:cli
npm run check:evidence-workbench
npm run check:public-source
```

Large corpus and runtime checks are intentionally separate. A pull request
must state which checks were run and which were not available.

## Reporting without model bytes

Prefer the canonical evidence envelope, analyzer/rulepack identities, the
failing JSON Pointer, and a minimized synthetic fixture. If a defect cannot be
reproduced without a restricted artifact, open a private security report or
contact the maintainer before transmitting any bytes.
The complete model-free template is in
[`docs/MODEL_FREE_BUG_REPORTING.md`](docs/MODEL_FREE_BUG_REPORTING.md).

## Public and private boundaries

The public repository is generated from an exact reviewed allowlist.
`npm run check:public-source` checks the editable source boundary and npm
commands. Release integrity is a separate check:
`node scripts/verify-public-source-export.mjs . --skip-executable-imports`
runs on an unchanged checkout, before installation or editing. Public PR CI
verifies the published base revision this way, then tests the proposed sources.
Contributors do not regenerate release hashes to make a code change pass.

Private rulepack generators, hosted infrastructure, restricted corpora, and
unreleased research modules are not accepted into the public tree. See
[`docs/PUBLIC_PRIVATE_BOUNDARY.md`](docs/PUBLIC_PRIVATE_BOUNDARY.md).

The development checks use ONNX Runtime's bundled CPU provider. The environment
setting above skips its separate CUDA download, not CPU inference or validation.
In PowerShell, set `$env:ONNXRUNTIME_NODE_INSTALL = "skip"` before `npm ci`.
For deliberate CUDA development, use the upstream `cuda12` installation option
instead. Published DEEPBOM npm/Python packages do not depend on onnxruntime-node.
