// Static, credential-free recipes. No upload is performed by the analyzer.
export const DEPENDENCY_TRACK_UPLOAD = `#!/bin/sh
set -eu
: "\${DTRACK_URL:?Set the Dependency-Track API base URL (https://...)}"
: "\${DTRACK_API_KEY:?Set a BOM-upload API key}"
: "\${DTRACK_PROJECT_UUID:?Set the destination project UUID}"
case "$DTRACK_URL" in https://*) ;; *) echo 'DTRACK_URL must use HTTPS' >&2; exit 1;; esac
cd -- "$(dirname -- "$0")"
curl --fail-with-body --silent --show-error \
  -H "X-Api-Key: $DTRACK_API_KEY" \
  --form-string "project=$DTRACK_PROJECT_UUID" \
  -F "bom=@product.cdx.json;type=application/vnd.cyclonedx+json" \
  "\${DTRACK_URL%/}/api/v1/bom"
printf '\\nUpload accepted is not a completed import. Check the project BOM-processing status and inventory.\\n'
`;
export const INTEGRATION_README = `# DEEPBOM product BOM integration

product.cdx.json is a native CycloneDX 1.7 document. Import this file into a
consumer supporting 1.7; Dependency-Track added support in 5.1. Keep the original
product BOM alongside this package. model-original.cdx.json and merge-receipt.json
retain the source model evidence and identity/remapping record.

The model is in components[], so consumers that inventory only that array can
find it. Existing product components and references are preserved. A dependency
edge is added only when explicitly selected; inventory inclusion alone does not
assert a runtime dependency. The receipt records that decision as a declaration.

The complete original model BOM is also JSON text in the model component's
properties entry named deepbom:integration:sourceBom. Native model-card fields,
hashes and DEEPBOM properties remain on the component. Model-card extension
properties are also copied to component properties: CycloneDX CLI 0.33.1 drops
the nested modelCard.properties during re-export. Detailed evidence remains
in the source BOM and copied declarations. Importers may omit or ignore extension
properties, model cards, annotations or evidence when displaying/re-exporting.
Retain these originals and compare hashes after any round trip.

Optional Dependency-Track upload (sends the BOM, not the model file):

1. Select a project and obtain an API key with BOM-upload permission.
2. Set DTRACK_URL, DTRACK_API_KEY and DTRACK_PROJECT_UUID in your environment.
   DTRACK_URL is the API server base URL without /api/v1; use HTTPS.
3. Review product.cdx.json, then run: sh upload-dependency-track.sh
4. Wait for BOM processing to finish. Verify the model name and SHA-256 in the
   destination inventory. HTTP acceptance alone is not successful ingestion.

This upload updates the chosen project's inventory. Upload the complete product
BOM, not an isolated model BOM to a project whose software inventory you need.
No credentials are included in these files. DEEPBOM has not contacted your server.

For automation: deepbom audit model.onnx --output-format cyclonedx \\
  --merge-bom software.cdx.json -o product.cdx.json
Add --bom-relationship dependency only to declare that relationship explicitly.

https://deepbom.org/guides/reference/bom-integration/
https://docs.dependencytrack.org/usage/cicd/
`;
