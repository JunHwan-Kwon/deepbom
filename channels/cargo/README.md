# DEEPBOM Cargo launcher

`cargo install deepbom` installs a small native launcher for the same generated
DEEPBOM analysis engine used by the npm and Python channels.

On first execution, the launcher downloads the engine, TFLite and GGUF WASM
kernels, a bounded self-test probe, and license notices matching its exact
package version and operating-system/architecture tuple from the corresponding
immutable GitHub Release. It
validates the strict release matrix, declared byte lengths, and every SHA-256
digest before committing files beneath `~/.deepbom/engines/<version>/`. Later
runs revalidate the cached files before execution and work offline.

```console
cargo install deepbom
deepbom audit model.tflite --compact
deepbom audit model.onnx --format cyclonedx
deepbom audit model.onnx --format sarif --output deepbom.sarif --fail-on high
deepbom capabilities --compact
deepbom self-test
deepbom engine install
deepbom engine verify --offline
deepbom audit model.onnx --compact --offline
```

`deepbom engine install` prepares the cache while online. With `--offline`, a
missing or invalid cache fails with setup exit **70** before any network request;
it never silently installs an engine. `deepbom engine verify` without `--offline`
refreshes the release manifest, but reuses assets whose length and SHA-256 already
match. With `--offline`, it checks only the cached manifest and files.

Setup failures (missing runtime, invalid cache, unsupported target, or launch
failure) return 70. Once the engine runs, its exit code passes through unchanged,
including policy block 2 and incomplete assessment 3. Keep setup diagnostics
separate from model evidence.

Upgrade the launcher with `cargo install deepbom --locked`. Each release has a
separate verified cache; old caches are retained for reproducible use. `cargo
uninstall deepbom` removes the launcher, not the engine cache or evidence. Remove
only an unused version directory under `DEEPBOM_HOME/engines/` when reclaiming
cache space; do not delete the entire data directory.

Supported release targets are Windows, Linux, and macOS on x86-64 and ARM64.
Set `DEEPBOM_HOME` to relocate the verified cache. A deliberate external engine
override requires both `DEEPBOM_ENGINE` and its exact
`DEEPBOM_ENGINE_SHA256`; no unbound executable is accepted.

The launcher contains no parser or numerical-analysis implementation. Static
provider/delegate placement remains predicted or conditionally eligible unless
identity-bound runtime evidence is imported.

For the installed version, `deepbom --help` and `deepbom capabilities --compact`
are authoritative. The current source inventory is maintained in the
[generated CLI reference](https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/CLI_REFERENCE.md).

## Corporate proxies and disconnected machines

HTTPS uses the operating system certificate verifier. Install your organization's
CA through its managed trust-store process. To select a PEM CA bundle explicitly,
set `SSL_CERT_FILE` to its absolute path. The bundle replaces trust roots for this
connection; malformed, missing or empty bundles fail with setup exit 70. Certificate
and hostname validation remain enabled. Never bypass TLS verification.

For a disconnected machine, run `deepbom engine install` on a connected machine
with the **same operating system, architecture and launcher version**. Copy that
version's complete `DEEPBOM_HOME/engines/<version>/` directory to the matching
location on the destination, then run `deepbom engine verify --offline`. Use
`--offline` for subsequent commands. The destination rechecks the manifest and
each file before executing the cached engine.
