# AI BOM source profile

Edit this file for one model release. The agent reads these sources and prepares
the native declaration JSON. An empty source means unknown, not permission to
invent a value. Do not put access tokens or private signing keys here.

- Organization:
- Model/release identifier:
- Local artifact path(s):
- Artifact SHA-256 or trusted release manifest, if known:
- Existing product BOM (optional):
- Product relationship: inventory (change to dependency only if declared)
- Output: CycloneDX 1.7 JSON
- Official guide: https://cyclonedx.org/guides/OWASP_CycloneDX-Authoritative-Guide-to-AI-ML-BOM-en.pdf
- Guide edition/revision used: record the edition actually consulted
- Release signing workflow (optional; name/link only):

| Guide topic | Publisher source URL or local file | Pinned revision / captured SHA-256 | Locator / notes |
| --- | --- | --- | --- |
| Component identity, release, supplier | | | |
| License and explicit license review | | | |
| Model task, architecture and intended use | | | |
| Training / evaluation datasets and lineage | | | |
| Quantization, conversion and calibration recipe | | | |
| Evaluation measurements and environment | | | |
| Limitations, risks and ethical considerations | | | |
| Build / deployment workflow and dependencies | | | |

For each copied declaration, the agent writes an `authoring.claim_sources` row in the declaration block with
`input_pointer`, `source`, `revision_or_sha256`, `locator`, `claim` and
`status: DECLARED_UNVERIFIED`. Use explicit `null` for unavailable revision data.
A dataset mentioned in a paper is not automatically a training dataset for these
exact model bytes. A measurement needs its evaluated artifact and environment.

Keep missing claims in a separate `unresolved` list with reasons. Save document
snapshots only when authorized; a URL by itself is not evidence of authenticity.

## Requested deliverables

- Native model BOM; optional combined product BOM.
- Declaration input, per-claim source records, and unresolved claims.
- Validation and artifact reconciliation results with actual coverage.
- File manifest for the configured signing workflow; signature only if actually produced.

## Agent-completed declaration

Obtain a template bound to the exact artifact from DEEPBOM. Add exactly one
`deepbom-bom-input` fenced JSON block below. Preserve both artifact hashes and
include `authoring.claim_sources` and `authoring.unresolved`. This source-only
profile becomes importable after the agent completes that block.
