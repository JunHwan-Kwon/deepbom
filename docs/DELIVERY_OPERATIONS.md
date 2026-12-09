# Delivery Operations

DEEPBOM separates public installation-channel delivery from private hosted-web
delivery. Both surfaces consume the same reviewed analyzer sources and release
schemas, but they do not share credentials or automatic triggers.

## Measured baseline

The machine-readable record is `config/delivery-operations.v1.json`.

| Observation | Result | Wall time |
| --- | --- | ---: |
| Linux 1.109.0 web preflight basis | 98 parser, IR, export, metadata-link, cache and deployment checks; self-referential delivery record checked separately | 258.792 s |
| Linux 1.109.0 channel build | npm tarball, MCPB, Linux executable, Python wheel and Cargo source | 13.455 s |
| Linux 1.109.0 platform smoke | Installed Python and standalone TFLite/ONNX execution | 52.445 s |
| Linux 1.109.0 release equivalence | Installed npm/MCP and native/Python/Cargo parity, capability and tamper checks | 175.213 s |
| Public channels 1.94.4 | All platform and registry jobs completed; later superseded after a fresh Cargo install exposed Windows stack pressure | 443 s critical path |
| Public channels 1.94.5, attempt 1 | Every product gate, npm, and PyPI passed; Cargo alone failed because the token lacked `publish-update` | 529 s critical path |
| Public channels 1.94.5, failed-job retry | Cargo publication only | 21 s |
| Fresh crates.io 1.94.5 smoke | install, local version, engine SHA-256, and real ONNX audit passed | pass |
| Private web 1.94.5 preflight | 58 bounded parser, export, cache, privacy, and deployment-contract checks; no browser or corpus matrix | 140.6 s |
| Private web 1.94.6 preflight | same bounded 58-check production contract after release-identity alignment | 147.4 s |
| Local Windows channel build | npm, single executable, Python wheel, and Cargo launcher source after generated-directory filtering | 145.757 s |
| Local Windows platform smoke | installed Python and standalone TFLite/WASM plus ONNX parity | 198.7 s |
| Local Windows 1.94.6 channel rebuild | version-aligned npm, executable, Python wheel, and Cargo launcher source | 225.2 s |
| Local Windows 1.94.6 platform smoke | installed Python and standalone TFLite/WASM plus ONNX parity | 194.1 s |
| Local Windows full channel equivalence | installed npm and Python, five formats, two package forms, standalone/Cargo parity, and WASM tamper rejection | 327 s |
| Local Windows 1.94.6 release-contract equivalence | npm full-format and command parity, native/Python execution, Cargo binding, and npm/Python WASM tamper rejection | 446.3 s |
| Local Windows 1.94.6 public-PR channel equivalence | npm full-format and command parity plus npm WASM tamper rejection; native/Python/Cargo execution reserved for release | 51.7 s |
| Packaged public CLI corpus sweep | 113 hash-bound artifacts; bounded human and compact JSON output in fresh processes | 403.9 s |
| CLI automation contract 1.95.0 | capability discovery, canonical envelope, pinned OASIS SARIF validation, finding policy, structured errors, reproducible timestamp, and atomic output | 4.3 s |
| Private web 1.95.0 preflight | 69 bounded parser, export, cache, privacy, CLI identity, and deployment-contract checks; no browser or corpus matrix | 121.825 s |
| Private web 1.96.0-dev preflight | 73 bounded parser, export, Artifact Evidence IR construction/consumer, applicability, cache, privacy, CLI identity, and deployment-contract checks; no browser or corpus matrix | 155.533 s |
| Private web 1.96.0 preflight | 73 bounded parser, export, Artifact Evidence IR construction/consumer, applicability, cache, privacy, CLI identity, and deployment-contract checks; no browser or corpus matrix | 150.910 s |
| Local Windows 1.95.0 channel build | npm, executable, Python wheel, and Cargo launcher with the automation module and no protected source | 150.626 s |
| Local Windows 1.95.0 platform smoke | native executable and installed Python capability discovery plus TFLite/WASM and ONNX execution parity | 173.056 s |
| Local Windows 1.95.0 release-contract equivalence | capability, envelope, SARIF, and policy parity plus all prior npm, native, Python, Cargo, format, and tamper contracts | 557.443 s |
| Local Windows 1.96.0 channel build | release-version npm, executable, Python wheel, and Cargo launcher | 216.515 s |
| Local Windows 1.96.0 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 179.016 s |
| Local Windows 1.96.0 release-contract equivalence | npm full-format/package and command parity, native/Python execution, Cargo binding, and packaged-WASM tamper rejection | 582.732 s |
| Private web 1.96.1 preflight | 73 bounded parser, export, Artifact IR, cache, privacy, and deployment checks; no browser or corpus matrix | 142.745 s |
| Local Windows 1.96.1 channel build | release-version npm, executable, Python wheel, and Cargo launcher | 213.834 s |
| Local Windows 1.96.1 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 179.704 s |
| Local Windows 1.96.1 release-contract equivalence | npm full-format/package and command parity, native/Python execution, Cargo binding, and packaged-WASM tamper rejection | 575.075 s |
| Private web 1.96.2 preflight | 75 bounded parser, export, Artifact IR, ONNX conflict-capsule, cache, privacy, and deployment checks; no browser or full-corpus matrix | 160.052 s |
| Local Windows 1.96.2 channel build | release-version npm, executable, Python wheel, and Cargo launcher | 288.582 s |
| Local Windows 1.96.2 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 234.030 s |
| Local Windows 1.96.2 release-contract equivalence | npm full-format/package and command parity, native/Python execution, Cargo binding, and packaged-WASM tamper rejection | 652.106 s |
| Fresh crates.io 1.96.2 TFLite audit | failed after verified engine/WASM download because the versioned release filename did not satisfy the engine's canonical local WASM filename | 39.4 s |
| Private web 1.96.3 preflight | 75 bounded checks including the Cargo release workflow contract and service-worker v548 identity | 153.327 s |
| Local Windows 1.96.3 channel build | release-version npm, executable, Python wheel, and corrected Cargo launcher | 268.264 s |
| Local Windows 1.96.3 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 221.351 s |
| Local Windows 1.96.3 release-contract equivalence | npm full-format/package and command parity, native/Python execution, Cargo binding, and packaged-WASM tamper rejection | 653.126 s |
| Private web 1.96.4 preflight | 78 bounded checks including CycloneDX draft/perspective and conversion-receipt contracts | 140.890 s |
| Local Windows 1.96.4 channel build | release-version npm, executable, Python wheel, Cargo launcher, and public/private boundary | 225.892 s |
| Local Windows 1.96.4 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 183.461 s |
| Local Windows 1.96.4 release-contract equivalence | npm full-format/package and command parity, native/Python execution, Cargo binding, and packaged-WASM tamper rejection | 548.503 s |
| Private web 1.96.5 preflight | 80 bounded checks including heavy-WASM main-thread exclusion and metadata range-worker contracts | 175.733 s |
| Local Windows 1.96.5 channel build | release-version npm, executable, Python wheel, Cargo launcher, and public/private boundary | 284.038 s |
| Local Windows 1.96.5 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 227.984 s |
| Local Windows 1.96.5 release-contract equivalence | npm full-format/package and command parity, native/Python execution, Cargo binding, and packaged-WASM tamper rejection | 668.305 s |
| Private web 1.96.10 preflight | 84 bounded checks including MCP lifecycle, registry metadata, Artifact IR, cache, privacy, and deployment contracts | 182.382 s |
| Local Windows 1.96.10 channel build | npm with MCP server, executable, Python wheel, Cargo launcher, and public/private boundary | 104.475 s |
| Local Windows 1.96.10 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 260.045 s |
| Local Windows 1.96.10 release-contract equivalence | installed MCP 2025-11-25 negotiation and ONNX/TFLite/GGUF audit plus npm, Python, standalone, Cargo, and tamper parity | 433.065 s |
| Local Windows 1.96.10 full quality | 207 parser, Artifact IR, MCP, browser, export, robustness, package, and source-boundary checks | 1,862.022 s |
| Private web 1.96.11 preflight | 84 bounded checks after external-review defect, summary, MCP, Artifact IR, cache, privacy, and deployment contracts | 158.546 s basis; final preflight recorded in the machine ledger |
| Local Windows 1.96.11 channel build | npm with MCP server, executable, Python wheel, Cargo launcher, and public/private boundary | 220.704 s |
| Local Windows 1.96.11 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 183.407 s |
| Local Windows 1.96.11 release-contract equivalence | installed npm, MCP, Python, standalone, Cargo, self-test, and tamper contracts | 520.079 s |
| Private web 1.96.12 preflight | 84 bounded checks including the external-review boundary corpus, finding registry, semantic diff, Artifact IR, cache, privacy, and deployment contracts | 176.725 s |
| Local Windows 1.96.12 channel build | npm with MCP server, executable, Python wheel, Cargo launcher, and public/private boundary | 215.842 s |
| Local Windows 1.96.12 platform smoke | installed Python and standalone TFLite/WASM plus ONNX execution parity | 181.819 s |
| Local Windows 1.96.12 release-contract equivalence | installed npm across five formats and two package forms plus MCP, Python, standalone, Cargo, diff, self-test, and tamper contracts | 584.402 s |
| Private web 1.97.1 preflight | 83 bounded checks including ChatGPT file-input/result-bridge contracts and main-thread exclusion for heavy TFLite WASM; no browser or full-corpus matrix | 146.925 s |
| Local Windows 1.97.1 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, and public/private boundary | 69.811 s |
| Local Windows 1.97.1 platform smoke | installed Python and standalone TFLite/WASM plus ONNX parity, typed Python values, and policy-gate exceptions | 178.427 s |
| Local Windows 1.97.1 release-contract equivalence | installed npm across five formats and two package forms plus MCP, Agent Skill, Python, standalone, Cargo, verify/diff/explore, and tamper contracts | 518.668 s |
| Private web 1.97.2 preflight | 83 bounded checks including ChatGPT contracts and the explicit private-repository attestation fallback; no browser or full-corpus matrix | 146.420 s |
| Local Windows 1.97.2 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, and public/private boundary | 64.851 s |
| Local Windows 1.97.2 platform smoke | installed Python and standalone TFLite/WASM plus ONNX parity, typed Python values, and policy-gate exceptions | 178.078 s |
| Local Windows 1.97.2 release-contract equivalence | installed npm across five formats and two package forms plus MCP, Agent Skill, Python, standalone, Cargo, verify/diff/explore, and tamper contracts | 518.889 s |
| Private web 1.97.3 preflight | 83 bounded checks including the checkout-bound published-provenance fallback; no browser or full-corpus matrix | 141.288 s |
| Local Windows 1.97.3 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, and public/private boundary | 70.479 s |
| Local Windows 1.97.3 platform smoke | installed Python and standalone TFLite/WASM plus ONNX parity, typed Python values, and policy-gate exceptions | 179.632 s |
| Local Windows 1.97.3 release-contract equivalence | installed npm across five formats and two package forms plus MCP, Agent Skill, Python, standalone, Cargo, verify/diff/explore, and tamper contracts | 518.137 s |
| Private web 1.97.4 preflight | 83 bounded checks including ChatGPT file-input/result-bridge, portable plugin, host-selection evidence, cache, privacy, and deployment contracts; no browser or full-corpus matrix | 147.194 s |
| Local Windows 1.97.4 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, portable plugin, and public/private boundary | 66.016 s |
| Local Windows 1.97.4 platform smoke | installed Python and standalone TFLite/WASM plus ONNX parity, typed Python values, and policy-gate exceptions | 179.543 s |
| Local Windows 1.97.4 release-contract equivalence | installed npm across five formats and two package forms plus MCP, Agent Skill, Python, standalone, Cargo, verify/diff/explore, and tamper contracts | 521.878 s |
| Private web 1.98.0 preflight | 83 bounded checks including Common Model IR, safe-source, visualization, ChatGPT/plugin, cache, privacy, and deployment contracts; no browser or full-corpus matrix | 136.155 s |
| Local Windows 1.98.0 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, portable plugin, Common Model IR, and public/private boundary | 150.326 s |
| Local Windows 1.98.0 platform smoke | installed Python and standalone parity plus typed values, policy gate, Model IR, visualization manifest, and path-with-spaces execution | 170.795 s |
| Local Windows 1.98.0 release-contract equivalence | installed npm, MCP, Agent Skill, Python, standalone, Cargo, Model IR/visualization, verify/diff/explore, and tamper contracts | 494.550 s |
| Private web 1.99.0 preflight | 85 bounded checks including ChatGPT and Claude remote MCP App contracts, Claude local MCPB metadata/privacy, Common Model IR, visualization, cache, privacy, and deployment contracts; no browser or full-corpus matrix | 169.822 s |
| Local Windows 1.99.0 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, portable plugin, Claude Desktop MCPB, Common Model IR, and public/private boundary | 79.082 s |
| Local Windows 1.99.0 platform smoke | installed Python and standalone parity plus typed values, policy gate, Model IR, visualization manifest, and path-with-spaces execution | 232.853 s |
| Local Windows 1.99.0 release-contract equivalence | installed npm, MCP, Agent Skill, Python, standalone, Cargo, Model IR/visualization, verify/diff/explore, and tamper contracts; Claude host approval remains a separate external validation | 587.673 s |
| Public channels 1.99.0, attempts 1-2 | five platform jobs passed; Windows x64 failed before publication while npm 11.6.2 acquired the official MCP Inspector (`ECOMPROMISED`); all publication jobs skipped | failed before publication |
| Private web 1.99.1 preflight | 85 bounded checks including the Windows npm-exec mitigation contract and the prior 1.99.0 product contracts; no browser or full-corpus matrix | 159.736 s |
| Local Windows 1.99.1 channel build | release-version npm, executable, Python wheel, Cargo launcher, Agent Skill, portable plugin, Claude Desktop MCPB, Common Model IR, and public/private boundary | 68.408 s |
| Local Windows 1.99.1 platform smoke | installed Python and standalone parity plus typed values, policy gate, Model IR, visualization manifest, and path-with-spaces execution | 225.218 s |
| Local Windows 1.99.1 release-contract equivalence | installed npm, MCP, Agent Skill, Python, standalone, Cargo, Model IR/visualization, verify/diff/explore, and tamper contracts | 581.534 s |
| Private web 1.99.2 preflight | 86 bounded checks including stable Agent/evidence contract fingerprinting and the prior product contracts; no browser or full-corpus matrix | 188.800 s |
| Local Windows 1.99.2 channel build | engine 1.99.2 packages with Agent/evidence contract 1.0.0, Claude Desktop MCPB, and public/private boundary | 36.100 s |
| Local Windows 1.99.2 platform smoke | installed Python and standalone parity plus Agent/evidence identities, typed values, policy gate, Model IR, and path-with-spaces execution | 57.392 s |
| Local Windows 1.99.2 release-contract equivalence | installed npm, local MCP, stable Agent Skill, Python, standalone, Cargo, Model IR/visualization, verify/diff/explore, and tamper contracts | 163.220 s |
| Private web 1.100.0 preflight | 86 bounded checks including format-neutral Model Summary, ChatGPT/Claude projection contracts, browser PNG derivation, cache, privacy, and deployment contracts | 150.909 s |
| Local Windows 1.100.0 channel build | npm, executable, Python wheel, Cargo launcher, Agent Skill, Claude Desktop MCPB, Model Summary, and public/private boundary | 29.699 s |
| Local Windows 1.100.0 platform smoke | installed Python and standalone parity plus Agent/evidence identities, TFLite/WASM, ONNX, policy gate, and path-with-spaces execution | 50.031 s |
| Local Windows 1.100.0 release-contract equivalence | installed npm and Cargo Model Summary parity plus MCP, Python, standalone, verify/diff/explore, visualization, and tamper contracts | 149.132 s |
| Private web 1.101.0 preflight | 87 bounded checks including SPDX artifact-export schema and identity checks | 155.549 s |
| Local Linux 1.101.0 channel build | npm, executable, Python wheel, Cargo launcher, and Claude Desktop MCPB | 12.440 s |
| Local Linux 1.101.0 platform smoke | installed Python and standalone self-test, TFLite/WASM, ONNX, and path-with-spaces execution | 45.145 s |
| Local Linux 1.101.0 release-contract equivalence | installed npm, MCP, Python, standalone, Cargo, visualization, and tamper contracts | 149.985 s |
| Local Linux 1.101.0 ChatGPT widget | narrow-panel export visibility, actual SVG/PNG/ZIP and schema-valid BOM downloads, image/download-URL handoff, optional URL failure | 23.993 s |

The 1.94.4 run is retained as timing and incident evidence. It is not a known-good
quality baseline. A registry success is never treated as sufficient without a
fresh installation and real artifact execution.

The 1.96.2 Cargo package is retained as an immutable incident record but is not
the recommended Cargo version. Its launcher stored the verified, versioned
release WASM under that remote filename while the engine resolves the canonical
`tflite_wasm_audit_bg.wasm` name. Version 1.96.3 separates remote and local
filenames and requires a real TFLite audit in the post-publication Cargo smoke.
The npm and PyPI 1.96.2 packages embed the canonical runtime asset and are not
affected by this Cargo-only defect.

The first local channel rebuild exceeded 604 seconds because a recursive source
copy included 3,989 generated Cargo files (1,380 MiB) from
`channels/cargo/target`. Channel assembly now excludes Cargo `target` and Python
build, dist, cache, and egg-info directories before packaging.

## Trigger policy

- Public quality runs only for pull requests that touch executable, corpus,
  package, workflow, or configuration paths, or by manual dispatch. It never
  runs for every push.
- Public channel publication is manual-only and requires an exact
  `channels-v<version>` tag when `publish=true`.
- Private full quality is manual-only and requires `DEEPBOM_ENABLE_CI=true`.
- Private Cloudflare delivery is manual-only and requires
  `DEEPBOM_ENABLE_DEPLOY=true`.
- Documentation-only commits do not consume the public browser/package matrix.
- The downloaded 113-artifact packaged CLI sweep runs locally for release
  qualification when shared parser, CLI, or corpus contracts change. It is not
  part of ordinary pull-request or web-deployment workflows.

## Gate ownership

| Change | Required local gate | Hosted gate |
| --- | --- | --- |
| Web layout, copy, or browser orchestration | `npm run check:deploy`, `npm run build:release`, dist asset and budget checks | Manual private web deploy |
| Parser or shared analysis calculation | `npm run check:cli`, `npm run check:formats`, affected exact check, then `npm run check:release` before publication | Public PR quality; private full quality when hosted UI is affected |
| Public package adapter | source/privacy/CLI checks on pull requests; exact tarball boundary after the channel build | Public PR quality for source contracts; package boundary and `--release-contract` only in the manual channel release |
| CLI command, option, or capability inventory | `npm run generate:cli-docs`, then `npm run check:cli-docs`; generated reference and channel links must be committed together | Public PR quality when executable or channel source changes |
| CLI automation output or exit contract | `npm run check:cli-automation`; add `npm run check:cli` when analysis routing changes | Public PR quality; full channel equivalence only before publication |
| Private WASM or rulepack generator | private WASM/rulepack checks plus public boundary checks | Manual private full quality and web deploy |
| Corpus manifest or aggregate evidence | corpus-specific deterministic verifier | Public PR quality only when public evidence changes |

The web deployment gate is the bounded `scripts/check-deploy.mjs` set. The
exhaustive release tier remains available as `npm run check:release`; it must not
be wired back into every Cloudflare deployment. The measured preflight budget is
300 seconds. The 1.109.0 baseline is 258.792 seconds for 98 non-self-referential checks. The budget increased from 240 seconds to include the common metadata schema and six-format evidence-link checks; the separate delivery-record check completes the 99-check gate. No product checks were removed.
Release-contract equivalence is a manual publication gate with a 720-second
budget; it is not repeated for ordinary pushes or web-only delivery. Local
release validation records channel construction and no-build equivalence as
separate stages so a slow build cannot be mistaken for an analysis mismatch.

## Cross-platform release rule

Every release still builds and executes the native engine and Python wheel on
Windows, Linux, and macOS for x86-64 and ARM64. Platform jobs run TFLite/WASM
and ONNX parity. The platform-independent npm package, Cargo adapter, five file
formats, Core ML package, sharded SafeTensors repository, and WASM tamper checks
run once on Linux x64. This removes duplicate work without reducing platform
execution coverage. Public pull requests run the 51.7-second npm package gate;
they do not rebuild and launch the same 92 MiB native engine through standalone,
Python, and Cargo adapters. The manual release invokes `--release-contract` to
close those adapter execution contracts exactly once.

## Retry rule

Do not dispatch a new release when one terminal registry job fails after all
immutable artifacts and upstream gates have passed. Correct the external state
and use GitHub's `rerun failed jobs` operation. A full rerun is required only if
source, tag, release assets, a dependency job, or a verification result changed.

Crate yanking is isolated in `crates-maintenance.yml`. It is manual-only, fixes
the crate name to `deepbom`, requires an exact confirmation phrase, and uses the
`crates-io` environment.

## Public and private alignment

The private monorepo is the source of truth. The public repository is rebuilt
from `config/public-source-files.v1.txt`, receives a clean-source manifest, and
must pass source-boundary, privacy, and channel-equivalence checks. Shared
calculations are changed once in the private source and exported; they are not
maintained as independent web and CLI implementations.

Public corpus records contain licensed small fixtures, pinned source identities,
hashes, reproducible scripts, and reviewed aggregate/per-artifact evidence.
Large downloaded model bytes, restricted artifacts, user models, clinical data,
raw private traces, unreleased research modules, and rulepack-generation inputs
remain outside the public export. Private GitHub may retain manifests and
non-sensitive receipts; large or restricted bytes belong in access-controlled
object storage or local verified caches, not ordinary Git history.

The 2.6.6 deployment gate includes clock-independent execution and conformance-tamper regressions. Its bounded preflight budget is 420 seconds (previously 360); the full-payload scan can run concurrently. Channel and hosted client results remain separately measured.
