# Use model evidence in a controlled review

DEEPBOM projects source evidence into review attachments. It does not assign a device class, determine legal substantial/significant change, recommend UDI-DI versus UDI-PI, authorize a release or certify conformity. Its intended purpose is engineering inspection and evidence preparation, not patient diagnosis or treatment. Assess qualification and validation obligations for the actual intended use.

## Availability

The commands below describe the source checkout on this branch. Web projection updates can precede installation-channel publication. Check `deepbom review --help` in the exact installed version before selecting an output or `--table`; the named CSV option is prepared for the next immutable package publication. Existing package tags are not changed by a web deployment.

## Prepare one reusable record

1. Export an evidence envelope and Artifact IR for each artifact. Include numerical receipts, semantic differences and scope-policy results for comparisons.
2. Open `/receipts/` or run `deepbom review --declarations-template --output annotations.json`.
3. In the v2 annotations, add `artifact_contexts` for each selected full SHA-256. Record product, module, declared medical purpose/MDAI status and the declaration source. Runtime products/versions require their own source reference; a format/opset does not identify the installed runtime.
4. Build the review and optionally hash original files. A saved source contract is not authenticated merely because its digest is valid. Missing model bytes remain unchecked.
5. Review the intake/SOUP, risk-input, evidence-gap and SoA worksheets. Choose any named table for CSV, or download all tables in Excel/Word. BOM provenance stays bound to its original component and document digest; competing claims are retained separately. Unbound supplier/license/source notes never populate each artifact.
6. Large on-screen tables show at most 40 rows each; downloads retain all rows. Changing evidence or annotations cancels pending example loads and downloads for the previous selection.
7. Download the evidence bundle. Review the full local sources before sharing: the disclosure table withholds matched strings, but source JSON retains them.

```json
{
  "schema": "deepbom.review_declarations.v2",
  "artifact_contexts": [{
    "artifact_sha256": "REPLACE_WITH_FULL_SHA256_FROM_EVIDENCE",
    "product": "Product release candidate",
    "module": "Segmentation module",
    "module_purpose": "medical",
    "mdai": "yes",
    "source_reference": "Approved module allocation record",
    "runtimes": [{
      "name": "onnxruntime",
      "version": "1.20.0",
      "purl": "pkg:pypi/onnxruntime@1.20.0",
      "source_reference": "Deployment inventory: replace this example with your actual version"
    }]
  }]
}
```

The example is a declaration template, not an observed deployment or a runtime recommendation. Unknown versions remain empty. Legacy v1 annotations still load as unbound review context; they do not assign one module to all selected artifacts.

```sh
deepbom review envelope.json receipt.json gate.json --declarations annotations.json --artifact model.onnx --format bundle --output review.zip
deepbom review envelope.json --format csv --table risk_inputs --output risk-inputs.csv
deepbom review model-bom.json --format csv --table intake --output intake.csv
deepbom review envelope.json --format csv --table soa --output soa-worksheet.csv
deepbom review gate.json --format scope-plan --output predetermined-change.json
deepbom review envelope.json --format release-manifest --output release-identities.json
deepbom review envelope.json --format log-fingerprints --output log-identities.json
deepbom review envelope.json --declarations annotations.json --format cyclonedx --output model-inventory.cdx.json
deepbom review envelope.json --format threat-inputs --output threat-inputs.json
```

## Review outputs and boundaries

| Output | Practical use | Organization must supply |
| --- | --- | --- |
| Annex IV appendix / Word / HTML-PDF | Source-located identity, interface, structure, change and gap tables | System technical file, intended purpose, data, performance, oversight and legal applicability |
| Predetermined-change JSON and policy files | Preserve the exact declared machine policy and saved pass/block/pending result | Approved plan, initial assessment reference, performance criteria and legal decision |
| Module/runtime CycloneDX inventory | Model identities and declared dependency links for product BOM integration | Actual deployed inventory/version confirmation, licenses, vulnerability and VEX analysis |
| Release identities | Candidate full hashes for approved-model and supporting-member checks | Independently approved baseline, completeness review, authenticated delivery and product loader enforcement |
| Log identity JSON | Full hash, receipt digest and format for correlation | Runtime event capture, timestamps, retention and incident handling |
| STRIDE / disclosure / risk input tables | Evidence-backed technical prompts, located metadata patterns and explicit gaps | Product-specific threats, impacts, severity, probability, effectiveness and acceptability |

Metadata strings are untrusted data, never instructions. Pattern matches are review candidates, not proven secrets. Serialized output ports do not establish debug/unused outputs, and readable fields do not establish absence of encryption elsewhere. Numeric differences do not detect malicious intent or prove which training/conversion process occurred.

## Regulatory source status, checked 30 December 2026

The Commission gives 2 December 2027 for affected Annex III high-risk rules and 2 August 2028 for affected Annex I product-system rules. Applicability is system-specific; this is not a deadline decision for a particular medical device. [Commission AI Omnibus notice](https://digital-strategy.ec.europa.eu/en/news/ai-omnibus-enters-force).

Article 43(4)'s predetermined-change provision concerns high-risk systems that continue learning after placement or putting into service. A scope-policy pass is technical input, not a general exemption from reassessment. Annex IV 2(f) calls for more than a file-difference policy. [AI Act consolidated text](https://eur-lex.europa.eu/eli/reg/2024/1689), [Annex IV](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-4).

EN 18286:2026 supports the Article 17 requirements covered by its published reference; a DEEPBOM record does not establish implementation of that QMS standard. [Commission standardisation notice](https://digital-strategy.ec.europa.eu/en/library/first-harmonised-standard-supporting-ai-act-published-official-journal).

MDCG 2019-11 rev.1, MDCG 2018-5 and MDCG 2025-6 provide different qualification, identification and AI Act interplay contexts. Model hashes alone do not decide those questions. MDCG 2020-3 concerns the Article 120 legacy-device transition; do not present it as the universal MDR change-notification rule. [Commission guidance catalogue](https://health.ec.europa.eu/medical-devices-sector/new-regulations/guidance-mdcg-endorsed-documents-and-other-guidance_en).

## Validate the installed workflow

Use the validation starter kit, positive/negative/pending cases and representative independent field oracles. Prioritize false pass, false block, missing evidence, wrong identity and stale-engine scenarios. Intended use and consequences of failure determine effort; a product class alone does not set it.

See [delivery integrity acceptance fixtures](../integrations/integrity/README.md), [bounded upstream metadata observations](../integrations/huggingface/README.md) and [OCI evidence signing](../integrations/oci/README.md). These are explicitly run workflows, not hosted monitoring subscriptions. Organization keys authenticate user attestations; DEEPBOM maintainer signing keys remain reserved for maintainer evidence.

For supplier review, retain the release's self-SBOM, build provenance, package integrity manifest and exact engine/runtime packages from [GitHub Releases](https://github.com/JunHwan-Kwon/deepbom/releases). Review [security advisories](https://github.com/JunHwan-Kwon/deepbom/security/advisories), affected versions and CHANGELOG validation impact before updating. No LTS or support SLA is implied by source availability or version pinning.

## Reproduce field acceptance checks

The starter kit includes `field-oracles.py` and a recorded example: seven authored ONNX/SafeTensors files, 40 comparisons and zero mismatches in the disclosed environment. It compares full file hashes/lengths, tensor names/shapes/dtypes, ONNX operator order and fixed interfaces, and SafeTensors payload hashes using independent libraries. Every row retains expected/observed values, an IR pointer and the artifact identity. This is not a 134-model corpus result. TFLite, GGUF, Core ML, ExecuTorch and the listed untested fields remain explicitly unassessed by this runner.

The review renderer records `projection_version` independently of the original analyzer version. Projection 1.1.0 fixes provenance aggregation and graph-count display; existing Artifact IR and numerical receipts remain unchanged. The web source commit identifies the deployed projection. A package release continues to refer to its immutable published tag.

## Model identity in supplied BOMs

Conflicting SHA-256 declarations inside one model component are rejected instead of choosing the first claim. CycloneDX and SPDX 3 retain their explicit model typing. SPDX 2.3 has no `MODEL` package purpose: a DEEPBOM artifact export is recognized through its existing artifact annotation, whose envelope and package identity must agree. A generic `FILE` package or a model-like filename alone does not establish AI-model identity. All imported BOM identities remain declarations until the original bytes are separately checked.

Projection 1.1.1 returns detached review objects. Editing a review or its attachments cannot mutate the supplied IR, source receipts, another review, or the shared crosswalk.

Word and Excel display XML-disallowed characters as literal `\uXXXX` escapes and preserve complete Unicode characters when abbreviating long cells. Their text-representation note explains this projection; the bundled review/source JSON remains the complete original-value reference.

Projection 1.1.2 checks embedded numerical receipts and scope gates inside a comparison session using the same validators as standalone evidence. The bundle retains both the nested source and its containing document with resolvable pointers. Repeated artifact identities do not hide an explicitly ordered timeline; identical receipt uploads are deduplicated. Multiple independent reports for one pair are not treated as successive versions without an explicit chain. Timelines support up to 128 distinct steps; larger source collections remain reviewable without a combined timeline.
