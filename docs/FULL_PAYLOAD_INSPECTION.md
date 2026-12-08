# Full payload and architecture-independent evidence

The initial model survey imposed a 2 GiB per-model full-download limit and a total transfer budget. Larger models received header inspection. That was a survey policy, not a limitation of what their weight bytes can reveal.

The full-payload scanner reads every selected byte, checks the pinned whole-file SHA-256, and records each tensor's payload hash, decoded count, NaN/infinity counts, zeros, negative zeros, extrema, mean, L2 and RMS. It streams bounded ranges and checkpoints complete files. There is no per-model or aggregate transfer cutoff. A checksum match and a completed numeric scan do not establish model accuracy or correctness of learned weights. Nonfinite values and invalid encodings remain explicit findings.

## Run a complete inspection

From the public repository checkout, install Python 3, NumPy and requests. The receipt producer records the actual NumPy version. The official GGUF decoder is downloaded at an exact commit and verified against pinned hashes; its license stays beside the downloaded files.

```sh
python -m pip install -r examples/integrations/requirements-full-payload.txt
python scripts/fetch-payload-decoder-sources.py
python scripts/prepare-full-payload-plan.py --output .local-validation/full-payload/plan.json
python scripts/scan-model-payloads.py \
  --plan .local-validation/full-payload/plan.json \
  --output .local-validation/full-payload/results \
  --workers 4
```

This selection is approximately 10.18 TB. Memory is bounded by chunk size and worker count; original weights are not retained by remote streaming. Network transfer and CPU time are substantial. Use `--repository owner/model` to inspect one model. Restart the same command to reuse completed file receipts; an interrupted file is rescanned. `summary.json` and `progress/*.json` distinguish completed files, in-flight reads, access failures and errors. The scanner uses an existing Hugging Face credential if configured, sends it only to the Hub, and strips authorization on cross-host redirects. It does not obtain access to gated repositories.

A complete hash requires the entire file. No range-only result is promoted to complete verification. All known selected tensor files are queued, including previously access-restricted inputs. Repositories without selected SafeTensors/GGUF weights are listed explicitly, not counted as successfully scanned.

## Observation and interpretation

- **Serialized structure:** names, shapes, dtypes, byte ranges, exact storage totals, shard ownership and name-prefix groups do not require an architecture registry. Every supplied configuration field is retained. Prefix groups are not executable graph edges.
- **Architecture semantics:** source-specific rules compare supported architectures with expected layouts and compute/state formulas. An unregistered name only limits those additional rules. SafeTensors does not encode execution order or operator connectivity.
- **Quantization:** original declarations, including unknown methods, nested configuration, exclusions and custom fields, are preserved. Named scale/code companions are observed separately from verified ownership. FP8 Linear and GPT-OSS MXFP4 layout checks are bound to pinned Transformers sources; other producer layouts remain explicitly partial.
- **Stored values versus reconstructed weights:** SafeTensors integer containers are scanned as stored codes unless a separate reconstruction contract applies. GGUF blocks are decoded with the pinned upstream implementation. A finite integer payload alone does not validate scale application or quantization quality.

The standard and Extended BOM exporters preserve these distinctions. Extended outputs from the updated analyzer retain the added observations. Older published BOMs and inspection receipts remain immutable; newer observation and full-payload downloads are linked separately in the model explorer. Do not interpret an older BOM as including a later scan.

## Additional file formats

`scan-pytorch-payload.py FILE --sha256 HASH --output RECEIPT.json.gz` inspects compatible torch.save ZIP state dictionaries without torch, pickle.load, global execution or repository code. A bounded opcode interpreter recognizes literal containers, typed storage and tensor rebuild declarations. It preserves shared storage, dense transposed views and exact integer extrema. Unsupported opcodes, storage encodings and non-dense views are explicit; they are not silently accepted.

`prepare-onnx-payload-plan.mjs` and `scan-onnx-external-payloads.py` bind external numeric ranges to an independently hashed ONNX graph and stream the entire sidecar. The BGE inspection covers all 389 declared external tensor ranges in its selected ONNX sidecar; this does not change the installed general CLI's separate memory limits.

`scan-selected-tflite-payload.mjs` uses the common Model IR/Weight IR path with an explicit full value budget. Coverage counts storage views; shared physical bytes must not be counted as unique model parameters.

## Verification and publication

```sh
python scripts/check-payload-numerics.py
python scripts/check-pytorch-payload.py
node scripts/check-serialized-structure-evidence.mjs
node scripts/check-floating-quantization.mjs
node scripts/check-model-observations.mjs
python scripts/check-full-payload-snapshots.py
```

The new NumPy implementation was compared against the earlier JavaScript decoder on 23 complete files and 8,441 tensors: payload hashes, exact counts and extrema, and finite moments where available (relative tolerance 1e-11; absolute tolerance 1e-12). All FP16/BF16/FP8 bit patterns, corrupted bytes, duplicate JSON keys, malformed shapes, dangerous pickle globals and out-of-bounds storage references have separate fixtures.

Use `snapshot-full-payloads.py --results RESULTS --plan PLAN --output NEW_DIRECTORY` to capture completed receipts. Existing checkpoint directories cannot be overwritten. Full payload receipts carry original file hashes, tensor records, source hashes and scope; they never contain the original weight arrays. Snapshot completion is per selected file/model, not a claim of AI lifecycle assurance.
