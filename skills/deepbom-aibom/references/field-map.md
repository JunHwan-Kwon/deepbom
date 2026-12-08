# Sources to CycloneDX 1.7 fields

Consult the [official guide](https://cyclonedx.org/guides/OWASP_CycloneDX-Authoritative-Guide-to-AI-ML-BOM-en.pdf)
and the [1.7 schema](https://cyclonedx.org/docs/1.7/json/) for exact constraints.
The official [CycloneDX skill](https://github.com/CycloneDX/skills) provides
chapter-level reference material. Guide editions and schema versions are distinct.
This mapping is DEEPBOM workflow guidance, not official specification text.

| Guide topic | Native declaration destination | Evidence needed |
| --- | --- | --- |
| Component metadata | `subject.supplier`, `subject.authors`, `subject.externalReferences`, `subject.licenses` | Explicit supplier/release/license records |
| Model parameters | `subject.modelCard.modelParameters` | Documented task, architecture, datasets; preserve observed inputs/outputs |
| Quantitative analysis | `subject.modelCard.quantitativeAnalysis` | Reported metric, evaluation conditions, model identity and source |
| Considerations | `subject.modelCard.considerations` | Publisher's intended uses, limitations, risks and mitigations |
| Additional information | `document.components`, `document.formulation`, `document.dependencies` | Named components and declared build/conversion/dependency records |

`subject` targets the model component, not the enclosing software product.
`document` targets top-level BOM sections. Use `urn:deepbom:subject` for native
references to the analyzed model and unique IDs for added objects. Dataset
references need their corresponding data components. An explicit license
expression must follow CycloneDX's licenses schema; do not use free text as a
license identifier. Do not encode draft 2.0-only fields as native 1.7 fields.

Preserve publisher sources in `authoring.claim_sources` inside the completed
`SOURCES.md` declaration block, even when a native field lacks a citation slot.
Include the completed profile in the final manifest. The BOM receipt preserves
the profile and per-claim records. Pointer coverage is checked; source-document
truth and publisher authenticity remain unverified.

Use the [DEEPBOM declaration contract](https://deepbom.org/guides/reference/bom-input/)
and [field support table](https://deepbom.org/guides/evidence-ir/standards/)
for supported native input and protected observations. SPDX 2.3 and 3.0.1 use
different native structures; select the matching exporter/template and do not
rename CycloneDX fields into SPDX fields.
