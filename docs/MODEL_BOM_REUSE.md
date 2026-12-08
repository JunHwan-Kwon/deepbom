# Use published model evidence in your BOM

For native-only or complete-analysis exports, see [Standard and Extended BOMs](BOM_VARIANTS.md). The new [six-file model collection](../evidence/models/variants/2026-12-08-full-analysis/README.md) preserves complete inspection results inside Extended BOMs. Earlier receipt-only snapshots remain available.

[Choose a model and download its BOM](../evidence/models/README.md) · [CycloneDX reference example](../examples/model-bom-reuse/product-reference.cdx.json) · [SPDX 2.3 reference example](../examples/model-bom-reuse/product-reference.spdx.json)

You can reference a published model BOM from your own BOM, or download it and use its model/file inventory as input to a BOM authoring tool. Each model has CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1 JSON, an `evidence.json` receipt, and download hashes in `catalog.json`. The receipts are ordinary JSON evidence, not another standard BOM format.

## Download and verify

1. Choose the repository and exact Hugging Face revision used by your product. Read the inspection status on the model page.
2. Download the BOM format your consumer supports, plus `evidence.json`. Keep the checksum from the catalog or model page.
3. For a permanent reference, use a raw GitHub URL containing a full commit SHA. The examples below already use a published commit, rather than a moving branch.
4. Verify the downloaded bytes before importing or attaching them. Compare the local deployment's revision and file identities with the receipt; a matching model name alone is insufficient.

This runnable example downloads the published Qwen/Qwen4-35B-A3B CycloneDX inventory and checks its bytes:

```sh
curl --fail --location --output model.cdx.json \
  'https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/180150d313e234bfa78066fbcd414405ab0248d1/evidence/models/boms/2026-12-08-approved-models/Qwen--Qwen4-35B-A3B-93d5c888/cyclonedx-1.7.json'
printf '%s\n' 'c4cab7af6863cfe5bddbc2c157d92ce8cc22bdae7434a204a2a3c90c1fdfe116  model.cdx.json' | sha256sum --check
```

On macOS, replace `sha256sum --check` with `shasum -a 256 --check`. For another model or format, use that document's own URL and SHA-256 from the catalog. A BOM's checksum identifies the BOM document; it is not a hash of the model weights.

## Reference the evidence from a product BOM

The downloadable examples describe a **synthetic product**. Replace its identity and confirm the actual relationship before reusing one. Neither example claims that a real product deploys this model.

| Format | How the example links the published model |
| --- | --- |
| CycloneDX 1.7 | The model component contains `externalReferences` of type `bom` and `evidence`, each with a pinned URL and SHA-256. The model name and repository revision remain explicit. |
| SPDX 2.3 | `externalDocumentRefs` preserves the external BOM's **document namespace** and checksum. A relationship targets `DocumentRef-Model:SPDXRef-Model`. An annotation carries the separate downloadable URL and evidence digest. |
| SPDX 3.0.1 | A complete model inventory is available for download. Import it with a consumer supporting SPDX 3.0.1 Core, Software and SimpleLicensing. The SPDX 2.3 linking example is not a 3.0.1 document. |

For SPDX 2.3, the namespace is an identifier and need not be a downloadable URL. Do not replace it with the raw GitHub URL: keep the namespace from the external document and retain the download locator separately.

An external reference records where evidence can be found. It does not guarantee that a downstream tool will fetch it automatically, merge its components or display every extension field. If your tool requires a local upload, download the JSON and supply it directly. The CycloneDX documents have been validated and converted with the official CycloneDX CLI; universal compatibility with all consumers is not claimed.

## Build or merge a product BOM

Import the model inventory as a separate BOM, or use a BOM authoring/merge tool to preserve its component identities, file records, inspection scope and evidence references within a product BOM. Resolve identifier collisions and validate the result against the target standard. Add product dependencies, deployment details and publisher declarations from your own evidence.

DEEPBOM's existing workspace/CLI/MCP product merge path accepts an artifact BOM with a verified SHA-256 on its model component. These repository inventories deliberately omit a single model hash because a repository can contain multiple files and unscanned payloads. They therefore **cannot be passed directly to that artifact merge path**. Use the reference examples for repository inventories, or inspect the actual local model artifact and use the [artifact integration workflow](https://deepbom.org/guides/reference/bom-integration/).

Whole-file checks, header-only checks, selected artifacts and uninspected declarations retain distinct meanings. A structure-only receipt supports the recorded tensor metadata and file structure; it does not establish weight values, a complete model digest, training provenance, measured quality or performance. These downloads contain no original model weights.
