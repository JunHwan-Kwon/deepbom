# Installation lifecycle review — 29 December 2026

## Scope

Reviewed installation, first execution, offline use, updates, failure reporting,
and removal across Python, npm, Cargo, the Claude Skill and local MCP deliveries.
Desktop and editor extensions were checked against their published release
metadata; this review does not qualify every GUI host or organization policy.
Analysis and Evidence IR algorithms are unchanged. Channel equivalence checks
compare the same parsed evidence across installed adapters.

## Findings and corrections

| Finding | Correction and regression coverage |
| --- | --- |
| CPU CI attempted an implicit CUDA download and failed on the NuGet connection | Set the upstream `ONNXRUNTIME_NODE_INSTALL=skip` option in all npm-installing CI jobs. Keep bundled CPU inference checks; require the setting in the workflow contract. |
| Python/Cargo setup failures reused policy exit 2 | Setup failures use 70. Engine decisions retain their codes. Python SDK exceptions remain compatible. Tested missing runtime, invalid manifest, process-launch failure and decision-code forwarding. |
| Cargo attempted first-run downloads despite `--offline` | Offline is enforced before installation. Missing or corrupt caches fail without creating files or replacing invalid bytes. Valid caches can be verified offline. |
| Cargo refreshed all engine assets during `engine verify` | Online verification still refreshes the immutable release manifest. Files already matching its size and digest are reused. A cache-mutation test prevents reuse of mismatched bytes. |
| Claude Code engine pins changed under an unchanged plugin version | Plugin version follows the published npm pin. Delivery checks require the versions to match, so host caches can observe updates. |
| Python documentation described six embedded-runtime wheels | Documentation now describes the common wheel and automatic pinned runtime dependency, including the first-install download cost and optional extras. |
| Desktop version was visible but its older engine was not | Get started separately identifies Desktop 0.1.3 and its published engine 2.9.0. pip/npm upgrades do not update installed applications. |
| Published-channel checks assumed all older releases used six wheels | Checks accept both the legacy wheel matrix and the common-wheel/runtime-dependency layout while requiring platform coverage. Exact release promotion still checks recorded hashes. |

## Packaging decisions

- Python: one common wheel plus a pinned platform runtime installed by pip. The
  2.9.6 engine wheel is 4,002,676 bytes. First installation also downloads the
  runtime (about 57 MiB on Linux x64); later engine updates reuse it when unchanged.
- npm: use the user's Node runtime. Do not bundle another runtime in every npm
  engine update. `npx` needs the package cached or a permitted initial download.
- Cargo: Rust installs the native launcher; the exact standalone engine is
  provisioned separately. Use `deepbom engine install` while online, then
  `deepbom engine verify --offline`. Cargo build scripts do not fetch engines.
- Claude conversation Skill: keep the small engine bundle for offline execution
  with host Node 20+. Python is a fallback. A host without Node and without an
  installation/network route cannot execute it; do not promise all plans work.
- Claude Desktop extension: keep the analyzer bundle and use the host runtime.
- Desktop: retain Electron for standalone GUI execution. Its roughly 100–140 MB
  installers cannot be replaced by the Python dependency change. Application and
  engine versions are independent and must be disclosed.
- Optional frameworks: static inspection must not install PyTorch, TensorFlow,
  CUDA or tracking clients. Python 3.9 is the base minimum; pinned Lightning,
  TorchMetrics, MLflow and W&B integrations may require Python 3.10 or newer.
- Removal: package managers own installed dependencies. Do not delete shared
  runtimes or user model/evidence directories as a side effect of uninstalling
  DEEPBOM. A dedicated virtual environment gives an explicit cleanup boundary.

The published Gemini and Antigravity extensions are 1.0.2 with engine 2.9.0;
they require their own application release to adopt a newer engine. This audit
records that fact rather than treating a central npm publication as an automatic
update of every bundled integration.

## Maintenance references

- [pip dependency resolution and installation](https://pip.pypa.io/en/stable/user_guide/)
- [pip uninstall](https://pip.pypa.io/en/stable/cli/pip_uninstall/)
- [Claude plugin loading and version-based caching](https://code.claude.com/docs/en/plugins/loading)
- [Claude plugin manifest](https://code.claude.com/docs/en/plugins/manifest-reference)
- [Published Desktop package metadata](https://github.com/JunHwan-Kwon/deepbom-desktop/blob/v0.1.3/package.json)

Release qualification is recorded in the installation-channel workflow, including
one identical Python wheel consumed on Windows, macOS and Linux, on x64 and
ARM64. The human-readable installation guide is [channels/README.md](../../channels/README.md).
