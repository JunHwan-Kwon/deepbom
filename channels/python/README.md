# DEEPBOM Python SDK and launcher

Install with `python -m pip install deepbom`. pip automatically installs the pinned
`nodejs-wheel-binaries` runtime for your platform; a separate Node installation
is not needed. The common DEEPBOM wheel contains Python, the canonical JavaScript
CLI and WASM modules. Runtime and code identities are verified before execution.
The runtime is reused on updates while its pinned version remains unchanged.
Both packages can be downloaded together for offline installation; execution
never downloads a missing runtime. Artifact parsers and static calculation rules
are not reimplemented in Python. Optional local framework adapters collect native
model state and training observations. Built-in SSIM and Generalized Dice use
the common WASM engine; optional external metric adapters retain their explicit
library version and aggregation contract.

The public SDK invokes that same verified engine and converts its
JSON and exit-code contracts into Python values and exceptions.

For trusted local PyTorch/Keras models, the development integration also provides
`inspect_native(model, ...)` and `monitor(model, ...)`, reusing the native collector
and common evidence engine. See [automatic development integration](https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/AUTOMATIC_DEVELOPMENT_INTEGRATION.md)
for minimal Torch, GradientTape and Keras examples, qualified versions, report
queries and the experimental TorchLens boundary. These local execution adapters
are separate from static file inspection and the hosted ChatGPT attachment path.

After a process crash, `deepbom.training.recover("evidence/run-1", timeout=30)`
or `deepbom training recover evidence/run-1 --timeout 30` validates persisted
observations and completes eligible immutable snapshot jobs. It does not resume
training or reconstruct lost buffered events. Active writers and mismatched
producer identities are rejected. The managed recovery path is qualified on
Linux CPU; legacy writer markers require explicit inspection.

The `inspect()` method and supported SDK policy are included from **2.1.0**.
Use pip to resolve both the common wheel and its platform runtime dependency. Previously published 2.0.0 wheels do not include these additions. See the
[SDK contract](https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/SDK_CONTRACT.md)
and [three runnable examples](https://github.com/JunHwan-Kwon/deepbom/blob/main/examples/integrations/README.md).

```python
from deepbom import (
    DeepBomPolicyBlocked, audit, inspect, capabilities, capture_contract, diff,
    tensor_inventory, tensors, verify_bom, verify_contract,
)

caps = capabilities()
envelope = audit("model.gguf")
summary = inspect("model.gguf")
selected = audit("model.gguf", sections=["summary", "findings"])
try:
    gated = audit("model.safetensors", gate="defects")
except DeepBomPolicyBlocked as blocked:
    gated = blocked.document
rows = tensors("model.gguf")
inventory = tensor_inventory("model.gguf")
comparison = diff("baseline.gguf", "candidate.gguf", tensors_only=True)
baseline = capture_contract("model.onnx")
contract_result = verify_contract("candidate.onnx", "baseline.interface-contract.json")
bom_result = verify_bom("model.onnx", "supplied.cdx.json")
```

`audit()` defaults to the canonical envelope, or to analysis selection when
`sections` are supplied without an explicit `output`. It accepts the CLI-equivalent
`gate="defects"` and `policy="engineering"|"regulatory"` controls plus explicit
timeout and maximum-output-byte bounds. `gate` and `policy` are mutually exclusive.
Exit 1 raises `DeepBomInvocationError`, exit 2
raises `DeepBomPolicyBlocked`, and exit 3 raises
`DeepBomIncompleteBinding`; exit 4 raises `DeepBomIdentityMismatch`. Policy
exceptions retain any completed JSON result
as `.document`. `tensors()` converts exact counts to Python `int` and decimal
ratios to `decimal.Decimal`; `tensor_inventory()` preserves the raw JSON document.
The SDK follows package semantic versioning from its first supported release;
native CLI/IR schemas retain their independent compatibility contracts.
`inspect()` returns the engine's `deepbom.review_summary.v1` unchanged, including
identity, coverage, separate finding classes and a hash-bound reinspection
command. Python dictionaries preserve the native JSON keys and null values.
The package includes `py.typed`; it does not provide separate parser logic.

From 2.3.0, `evidence_workflow(request, files={sha256: local_path})` connects
Snapshot IR, provenance, evaluation conditions and before/after checks through
the same common engine. `deepbom.evidence.export` explicitly sends the resulting
JSON to an existing MLflow or W&B run, or projects values into TensorBoard.
See the [workflow guide](https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/evidence-ir/SNAPSHOT_WORKFLOW.md)
and [synthetic example](https://github.com/JunHwan-Kwon/deepbom/tree/main/examples/evidence-workflow).
Native model execution remains a separate, explicit local operation.

```console
deepbom audit model.tflite --compact
deepbom audit model.onnx --format cyclonedx
deepbom audit model.onnx --format sarif --output deepbom.sarif --fail-on high
deepbom capabilities --compact
deepbom audit Model.mlpackage --compact
deepbom audit safetensors-repository/ --compact
deepbom audit model.pte --executorch-build deepbom.executorch-build.json --compact
deepbom verify model.onnx --bom supplied.cdx.json --render markdown
deepbom contract capture model.onnx -o baseline.interface-contract.json
deepbom capabilities --format agent-text
```

ONNX external data next to the model is discovered only from safe serialized
references. Use `--external-data-dir` to bind a different explicit root.
ExecuTorch PTE audits can additionally bind a selected source/build and binary
inventory with `--executorch-build`; backend execution remains unobserved.

Set `DEEPBOM_ENGINE` only for a deliberately supplied engine build and bind it
with `DEEPBOM_ENGINE_SHA256`. TensorRT options import configuration or observed
parser evidence; NVIDIA runtime libraries are not bundled.

For the installed version, `deepbom --help` and `deepbom capabilities --compact`
are authoritative. The current source inventory is maintained in the
[generated CLI reference](https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/CLI_REFERENCE.md).

This public channel package is licensed under Apache-2.0. Protected analyzers
and private rulepack-generation sources are not included.

## Claude conversation workspace and local MCP

The [Claude conversation Skill](https://deepbom.org/claude/#conversation) uses
a bundled npm engine first when its conversation workspace supplies Node.js 20+.
This Python package is the fallback: pip installs its pinned runtime dependency
automatically. Code execution is required; an MCP server is not. Uploaded attachments run in
Anthropic's conversation workspace, not on the user's computer. DEEPBOM does
not upload those artifact bytes to its service.

The command-line launcher returns **70** if it cannot resolve or launch its
verified engine. That is an installation failure, not policy block 2. The Python
SDK reports the same condition as `DeepBomInvocationError`. Completed engine
exit codes pass through unchanged. See the [installation lifecycle](https://github.com/JunHwan-Kwon/deepbom/blob/main/channels/README.md)
for updates, offline installation and safe removal of shared dependencies.

For a **local MCP client**, use the installed Python environment's absolute
interpreter path with arguments `["-m", "deepbom", "mcp"]`. This avoids a PATH
mismatch between the terminal and desktop application. `deepbom mcp` is also
supported. It waits silently for newline-delimited JSON-RPC on stdin; a lack of
a startup banner is expected. Verify installation separately with
`python -m deepbom self-test --compact`. The MCP client's working directory is
the default allowed model root. Do not broaden it to the whole home directory.

The [Desktop extension](https://deepbom.org/claude/#desktop) bundles its analyzer
and does not depend on a Python installation. Tool results enter Claude even
when the artifact bytes remain local.

### Runtime updates and optional integrations

The wheel depends on a separately published `nodejs-wheel-binaries` package; pip
installs the reviewed platform wheel automatically. The exact dependency and
executable digests are checked at launch. Runtime releases are monitored weekly
against both PyPI and the upstream Node release feed. The runtime distributor can
lag upstream Node security releases: the current reviewed PyPI release is 24.19.0,
while upstream Node 24.24.0 is available. For environments requiring that upstream
patch immediately, use the npm CLI with an organization-managed current Node
runtime until a reviewed Python runtime wheel is available. Do not disable
integrity checks or use `--no-deps` to bypass the runtime contract.

Framework extras accept compatible major versions rather than forcing the
framework version used in the initial validation environment. Python's own
version constraints still apply; an accepted version range is not a claim that
every framework release has been executed in DEEPBOM's test matrix.
