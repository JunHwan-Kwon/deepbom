# Standard and Extended BOMs

Choose a native BOM for a general inventory tool, or an Extended BOM when the recipient also needs the full DEEPBOM inspection. Both conform to the selected CycloneDX 1.7, SPDX 2.3 or SPDX 3.0.1 format. Extended is not a new BOM standard.

| Contents | Standard | Extended |
| --- | --- | --- |
| Native model/file identities, verified hashes and relationships | Yes | Yes |
| Available native license/model declarations and their boundaries | Yes | Yes |
| Complete JSON from the actual analysis run | No | Yes, embedded losslessly |
| Tensor names, shapes, types, offsets and per-tensor results that the analyzer produced | Native mappings only | All recorded fields |
| Structure, quantization, numerical results, findings and reasons for unassessed checks | Native mappings only | All recorded fields |
| Original model weights or newly inferred measurements | No | No |

The Standard projection removes DEEPBOM property payloads and structured DEEPBOM annotations while keeping native facts and human-readable scope statements. Names containing DEEPBOM as the generating tool are normal standard metadata. Extended includes the original detailed BOM as well as the unfiltered analysis for live exports. The two variants never promote an upstream-declared checksum to a locally verified checksum.

## Download published models

[Browse the complete model collection](../evidence/models/variants/2026-12-08-full-analysis/README.md). Each model has six files: three standards, with `.standard.json` and `.extended.json` variants. The [catalog](../evidence/models/variants/2026-12-08-full-analysis/catalog.json) supplies exact URLs, sizes and SHA-256 hashes. Existing receipt-only snapshots are retained unchanged.

The collection embeds all recorded structure-analysis fields, full tensor records, configuration declarations, architecture and quantization contracts, independent numerical-check records, and complete supplemental graph analysis. Full payload results are included only for files that were scanned. Access-restricted models and inputs exceeding limits remain explicitly uninspected. Recovery replays cached inputs, verifies original structure/contract hashes, and retains original graph JSON bytes. Payload scans are repeated and compared with recorded summaries; the new recovery provenance is identified separately from the old producer.

## CLI and SDKs

These options are implemented in the source checkout. Installed package availability depends on the release that contains this change.

```sh
node bin/deepbom.mjs audit model.onnx --output-format cyclonedx --bom-variant standard -o model.standard.cdx.json
node bin/deepbom.mjs audit model.onnx --output-format cyclonedx --bom-variant extended -o model.extended.cdx.json
node bin/deepbom.mjs audit model.onnx --output-format spdx --bom-variant extended -o model.extended.spdx.json
node bin/deepbom.mjs audit model.onnx --output-format spdx-3.0.1 --bom-variant extended -o model.extended.spdx3.jsonld
```

CLI BOM output defaults to Extended. Node SDK: `audit(path, {output:'cyclonedx', bomVariant:'extended'})`. Python: `audit(path, output='cyclonedx', bom_variant='extended')`. MCP `deepbom_export_bom` accepts `bom_variant: "standard" | "extended"`. The browser and MCP app panels expose a **BOM contents** selector. A transport or consumer size limit fails explicitly; it does not truncate evidence.

## Recover the full analysis

No DEEPBOM service, model download or network access is needed. Use Python 3's standard library:

```sh
python3 scripts/extract-extended-bom.py model.extended.cdx.json --output extracted-analysis
```

The extractor also accepts SPDX 2.3 and SPDX 3.0.1. It verifies compressed and decoded SHA-256 hashes and exact byte lengths, rejects duplicate/unsafe names and refuses to overwrite files. Outputs are complete JSON objects. Use `--max-block-mib` to set an explicit extraction limit (default 512 MiB).

Each evidence block records `name`, `media_type`, `encoding: "gzip+base64"`, `byte_length`, `sha256`, `compressed_sha256` and `content`. SHA-256 is calculated over the original UTF-8 JSON bytes, without normalization. Nulls, empty arrays, false/zero values, decimal strings and future analysis fields survive. Compression changes storage, not meaning. Model-weight tensors are described, not copied into the BOM as raw weight bytes.

| Standard | Extended payload location |
| --- | --- |
| CycloneDX 1.7 | `properties[]` entry named `deepbom:extendedEvidence`; `value` is a JSON string |
| SPDX 2.3 | `annotations[].comment`, a JSON string with schema `deepbom.bom_extended_evidence.v1` |
| SPDX 3.0.1 | An `Annotation` node with `contentType: application/json` and JSON in `statement`, bound to the document root element |

These are permitted native extension/annotation locations, not extra top-level keys. Native validators do not interpret the embedded payload; DEEPBOM separately validates its integrity and field conservation. Ordinary BOM tools can consume native inventory fields without understanding the extension. A third-party conversion that drops properties or annotations also drops Extended evidence; keep the original file or verify the decoded blocks after conversion.

SPDX 3.0.1 model-collection outputs use Core, Software and SimpleLicensing. AIPackage is not fabricated when required release/supplier declarations are absent. A schema-valid document is not evidence of completed numerical scans, model execution, training provenance, accuracy, safety or publisher authentication.

Independent [CycloneDX CLI 0.33.1 validation receipt](../evidence/models/variants/2026-12-08-full-analysis/validation-cyclonedx-cli.json): all 158 published CycloneDX documents passed, with file hashes retained.

## Reproduce the checks

```sh
node scripts/check-bom-variants.mjs
node scripts/model-evidence-variants.mjs check
```

The live-export test compares every field to an independently emitted CLI analysis, validates all six output variants, adds unknown future fields, and rejects corruption. The published-collection check verifies every source receipt, the expected artifact set, original structure and contract hashes, graph bytes, all compressed blocks, all three embedded copies, native schemas and references. Cache-only recovery for a new publication uses `scripts/model-evidence-full.mjs`; no inputs are fetched by that recovery command.
