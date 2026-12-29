# Python runtime dependency packaging

The Python adapter now declares `nodejs-wheel-binaries==24.12.0` as a normal pip
dependency. `pip install deepbom` installs the shared code wheel and the runtime
wheel selected for the host. No Node executable on PATH is needed or selected.
The runtime version matches the release pipeline's existing Node version.

## Contract

- Python CLI, SDK and managed native sessions use one verified argv resolver.
- The common wheel carries the canonical npm CLI and the same two WASM modules.
- Runtime distribution version, wheel tag and executable SHA-256 are pinned in
  `config/python-runtime.v1.json`. The dependency is located through distribution
  metadata without importing its Python module before checking the executable.
- Missing or modified runtime files fail before analysis; execution never installs
  dependencies or downloads a replacement. Explicit `DEEPBOM_ENGINE` overrides
  retain their existing SHA-256 binding requirement.
- Standalone/Cargo assets remain self-contained. This change does not rewrite any
  parser, arithmetic rule, Evidence IR or lineage decision.

## Release verification

One pinned Linux build creates the common wheel. Each of the six existing
platform jobs installs these same bytes in a fresh venv
with normal dependency resolution and executes the shared format/lineage checks.
The merge job checks every installed archive member across the six platform jobs,
ignoring ZIP timestamps only, then publishes one canonical common wheel. RECORD,
artifact digests, the exact runtime dependency and a 6 MiB common-wheel ceiling are
checked. Published wheel hashes and attestations must match the verified manifest.
The conversation Skill's hash-locked fallback includes the runtime wheel hashes.

## Size and deployment boundaries

The former Linux wheel was 43.63 MiB compressed; 42.18 MiB was its combined Node
executable and CLI. The code-only payload experiment was 3.78 MiB. The local 2.9.5 wheel is 4,003,066 bytes (3.818 MiB), with 15.492 MiB of
unpacked content. Final published size is recorded by the release workflow.

First installation still downloads the external runtime (the reviewed Linux
runtime wheel is about 57 MiB and also contains upstream support files). This
change removes repeated runtime copies from each DEEPBOM release; it does not
claim a smaller first-install total. The existing dependency is reused within an
environment while its version remains unchanged. Runtime upgrades still require
reviewed hashes and platform verification.

For offline installation, download both wheel dependencies in advance using
`pip download --only-binary=:all: deepbom==VERSION`, then install from the resulting
wheel directory with `pip install --no-index --find-links DIR deepbom==VERSION`.
A separately installed Node does not satisfy this pinned Python dependency.

No historical PyPI wheels are deleted or replaced. Existing 2.9.4 artifacts remain
immutable. A new release is needed before users receive this packaging.

## Local validation

On Linux x64, a fresh venv installed DEEPBOM 2.9.5 with the runtime through
normal pip resolution. `pip check` and self-test passed with an empty PATH.
A separate venv installed both hash-locked wheels with `--no-index` from a local
wheel directory and passed the same checks. Network namespace isolation was not
available in this host; the offline-install claim is limited to no registry
lookup during installation, not an operating-system network isolation test.

The installed runtime was modified by one byte: the adapter rejected it before
execution. Restoring the original byte restored execution. SDK argument/receipt
contracts, missing/version/tag/hash dependency controls, full installed-channel
equivalence (262.745 s), and platform smoke (74.923 s) passed. These local
observations do not replace the six-target publication workflow.

## Published qualification

Release run 52463978020 passed all six platform jobs, the identical-wheel merge,
release provenance, and npm/PyPI readback. The PyPI wheel is 4,002,508 bytes.
A fresh environment installed 2.9.5 directly from PyPI with its runtime dependency
and passed `pip check` and self-test with an empty PATH. A separate upgrade from
the original 2.9.4 Linux wheel removed the old bundled executable and installed
the runtime automatically. No old release files were rewritten.

The complete 130-check non-self-referential web gate passed in 580.938 seconds;
the delivery-contract check passes with these measured observations. The final
published runtime hashes and observations add about 8 KiB of development data;
the development-tooling source allocation includes 12 KiB for these records.
The existing runtime, per-file, startup and execution-time limits are retained.
