# DEEPBOM release channels

These adapters expose one analysis implementation through several installation
surfaces. They do not contain format parsers or numerical analysis logic.
The executable command inventory is maintained in the
[generated CLI reference](../docs/CLI_REFERENCE.md).

| Channel | How the runtime is supplied | Installation and update boundary |
| --- | --- | --- |
| npm / npx | Existing Node.js 20+ | npm installs the canonical CLI and WASM; npx may download a missing pinned package on first use |
| Python / pip | Automatic `nodejs-wheel-binaries` dependency | One common engine wheel; pip installs the pinned platform runtime once and reuses it until the pin changes |
| Cargo | Verified standalone engine cache | First online execution installs exact release assets; `--offline` never bootstraps a download |
| Claude conversation Skill | Bundled npm engine, host Node.js 20+ | Offline execution when the host supplies Node; Python installation is a fallback, not a prerequisite |
| Claude Desktop MCPB | Bundled engine, host Node.js | Install the extension; no separate pip or npm installation |
| Claude Code plugin | Pinned npm engine through npx | Requires Node/npm and an initial download; plugin and engine pins advance together |
| DEEPBOM Desktop | Bundled Electron and engine | Independent application release; pip/npm updates do not update it |
| Browser / remote MCP App / Hugging Face Space | Browser and hosted application | No local language-runtime installation; application assets need network access |

The Python wheel is about 4 MiB. Its runtime dependency still needs a platform
runtime download on first installation (about 57 MiB on Linux x64 for the pinned
Node release). Splitting the packages saves repeated runtime downloads on engine
updates, not the total cost of a fresh installation. Platform runtime artifacts
are hash-bound in `config/python-runtime.v1.json`; pip resolves their installation.
No launcher downloads a missing Python dependency during analysis.

Framework and tracking integrations remain optional extras. Static file inspection
does not install PyTorch, TensorFlow, CUDA, or tracking clients. The base Python
package supports Python 3.9+; individual extras have stricter interpreter/platform
requirements. Check their declared requirements when creating an environment.

Use a virtual environment to isolate a Python installation. Upgrade with
`python -m pip install --upgrade deepbom`, then run `python -m pip check` and
`python -m deepbom self-test --compact`. Uninstall with
`python -m pip uninstall deepbom`; pip intentionally leaves dependencies in place.
Do not remove a shared runtime automatically. Remove a dedicated virtual
environment when the entire installation is no longer needed, keeping model files
and evidence outside it. For offline provisioning, use `pip download deepbom`
on a matching platform and install the complete wheel set with
`pip install --no-index --find-links <wheel-directory> deepbom`.

Python and Cargo setup failures return **70**, separately from completed engine
results (including policy block 2, incomplete 3, and identity mismatch 4). The
Python SDK preserves its typed `DeepBomInvocationError` for setup failures.

`scripts/check-channel-equivalence.mjs` installs the generated npm tarball and
Python wheel into isolated environments, then compares complete parsed JSON
from all runnable adapters for real single-file and multi-file artifacts. A
channel release is invalid if any value diverges.

The Cargo launcher accepts a deliberately supplied engine only when
`DEEPBOM_ENGINE_SHA256` binds it. Otherwise, first execution downloads the exact
version/platform engine matrix, executable, WASM kernels and supporting assets
from the matching immutable GitHub Release. Declared lengths and SHA-256 digests are checked
before an atomic cache commit; cached files are revalidated before execution.

`.github/workflows/release-channels.yml` is manual-only. It builds and installs
one common Python wheel on six platform runners plus six standalone engines,
verifies their manifests and wheel `RECORD` ledgers, compares channel output, and can publish npm, PyPI, Cargo, and
immutable GitHub Release artifacts only from the
exact `channels-v<version>` tag. Publication uses registry-bound OpenID Connect
Trusted Publishers and the protected GitHub environments `npm` and `pypi`.
No npm or PyPI publishing credential is stored in GitHub Secrets, the workflow,
the package, or the repository. The first crates.io release uses a scoped
`publish-new` bootstrap secret; subsequent Cargo releases use crates.io Trusted
Publishing and remove that secret.

## License boundary

Published npm, PyPI, and launcher-channel artifacts are licensed under
Apache-2.0 using `channels/LICENSE`. The private monorepo, protected analyzer,
rulepack generators, private roadmap, and unreleased research modules are not
relicensed by channel publication. The channel build uses an esbuild input
graph check and an exact package-member check to prevent those private sources
from entering a public distribution.
