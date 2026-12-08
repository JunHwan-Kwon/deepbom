# CycloneDX 1.6 input validation

Official JSON schemas retrieved from the CycloneDX specification 1.7 tag, which retains earlier versions. `schema-lock.json` pins the source URL and SHA-256 of each file. DEEPBOM accepts these input versions for product BOM integration and emits CycloneDX 1.7; it does not down-convert model evidence.

Regenerate offline validators with `node scripts/generate-bom-validators.mjs`; verify with `--check`.
