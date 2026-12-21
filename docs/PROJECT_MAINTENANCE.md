# Project maintenance

This is the working procedure for maintaining DEEPBOM's public code, documentation,
inspection methods and delivery. It extends the existing contribution, security
and release contracts; it does not authorize publishing credentials, private
modules or model bytes. Current source is not synonymous with an installed release.

## Sources of truth and code ownership

| Subject | Source of truth | Maintenance rule |
| --- | --- | --- |
| Format maturity and machine contracts | `web/lib/public-product-contracts.js` | Change the shared contract and its regression checks together. |
| Format recognition | `web/lib/model-file.js` | Keep recognition separate from semantic and payload coverage. |
| Inspector implementation/check entry points | `config/inspection-reference.mjs` | Every advertised format needs public source and focused-check links. |
| CLI options and commands | Executable help/capabilities; `scripts/generate-cli-docs.mjs` | Generate references; do not hand-maintain a second option list. |
| Findings | Finding rule registry and `scripts/check-finding-rule-registry.mjs` | Preserve IDs, kind, evidence pointers and interpretation. |
| Calculations | Shared parser/IR owners and `docs/TERMINOLOGY_AND_NUMERIC_CONTRACT.md` | UI and export projections must not introduce a second formula. |
| Scalar storage contracts | `config/scalar-types.v1.json` | Keep generated widths and shared exact arithmetic in sync. |
| BOM mappings | Standard field catalog and export implementations | Validate schema, meaning, conservation and embedded evidence separately. |
| Release identity | `release/version.json` and channel qualification receipts | Web, package, agent, schema and evidence snapshot versions remain distinct. |
| Published model checks | Immutable `evidence/models/` snapshots | Add a new snapshot; never rewrite history to reflect a later scan. |
| Public distribution | `config/public-source-files.v1.txt` and `PUBLIC_SOURCE_MANIFEST.json` in the public export | Review exact members and hashes before publishing. |

`CODEOWNERS` identifies the repository maintainer for review routing. It is not
branch protection, a second reviewer, or an automatic approval rule. GitHub
repository settings and actual reviews determine merge enforcement.

## Issue intake and triage

Use the calculation/extraction, coverage-request and documentation forms. A useful
report identifies a version or build, format, immutable artifact identity,
command, output JSON Pointer, expected value and observed value. Prefer a tiny
synthetic reproducer. Security reports follow `SECURITY.md`.

Triage in this order:

1. Confirm reproducibility and the affected channel/version.
2. Distinguish a calculation or parser defect from a documented evidence gap,
   unsupported producer layout, dependency failure, or policy decision.
3. Record the invariant and independently established expected result.
4. Choose a bounded fix with a regression and name affected exports/consumers.
5. Link validation and delivery evidence when closing the report. A code merge
   alone does not mean an installed package has received the fix.

Prioritize identity corruption, silent incorrect calculations, lost evidence and
fail-open verification. Unsupported evidence must remain explicit. Do not create
severity or release-blocking policy from the mere presence of an unknown value.
No public response-time promise is made by this procedure.

## Change method

For parser or numeric changes, the first useful artifact is a failing example and
an expected result derived independently of the production implementation. Use
exact arithmetic, a source-pinned specification/producer fixture or a separately
implemented oracle. Cover zero dimensions, scalar shapes, large exact counts,
nonfinite values, invalid ranges and unsupported encodings when relevant.

Preserve the dependency direction: artifact parsing -> common evidence/IR ->
consumer projection. A browser label, CLI renderer or BOM exporter should not
recalculate a parser's result with a different formula. Keep model execution in
explicit execution entry points. A tensor-name prefix is not an executable edge;
integer codes are not reconstructed weights without the corresponding contract.

For a support addition, record the format/version, producer/layout, input limits,
required sidecars, extracted fields, calculation method, unsupported cases and
output locations. Run the relevant checks before changing the support description.
A broad format label is not a claim to understand every architecture or operator.

## Select validation by impact

Install the lockfile dependencies with `npm ci` and run `npm test` for the
shared public contributor suite (CLI, SDK, local MCP and format contracts).
Build the local workbench with `npm run build:web`.
Use Python requirements only for checks that need them. The public checkout
includes the packaged core; hosted build inputs are separate.

| Change | Initial commands | Additional validation when affected |
| --- | --- | --- |
| Docs / inspector reference | `npm run generate:inspection-reference`, `npm run check:project`, `npm run check:cli-docs` | Browser navigation/search/mobile checks after site assembly |
| Parser / calculation | Focused commands in the inspection reference | `npm run check:formats:core`, independent oracle, malformed/partial cases |
| Shared product contract | `npm run check:public-product-contracts`, `npm run check:expected-output` | CLI / SDK / MCP / browser contract checks for changed surfaces |
| BOM output | `node scripts/check-bom-variants.mjs` and standard-specific checks | External validator, native semantic references and extraction round trip |
| Full-payload numeric method | `python scripts/check-payload-numerics.py` | Receipt validation, decoder pins, independent comparisons, new producer identity |
| Evidence publication | `.github/workflows/model-evidence.yml` commands | Immutable history, source hashes, BOM budgets and completed coverage |
| Installation release | Existing release/channel workflow | Six platform targets and installed-channel equivalence before stable promotion |

`npm run check:project` checks reference freshness, source/check paths, generated
navigation/search and local documentation links. It does **not** execute every
format check or certify numerical correctness. CI also runs the pinned expected
sample and public product-contract checks. Heavy corpus scans are explicit;
ordinary documentation CI must not download the full public model collection.

State actual results, command versions and skipped checks in the change
submission. A skipped test is not a pass. Retest after a relevant change or
failure; repeating the same successful suite without a changed basis adds no
qualification evidence.

## Documentation and public-source updates

1. Edit the source page in `web/guides/`; register it in `docs-catalog.js`.
2. Update the inspector ownership map only when its source/check entry points change.
3. Run `npm run generate:inspection-reference` and `npm run check:project`.
4. If CLI behavior changed, regenerate the CLI reference and run its check.
5. Assemble the website and run the existing link, browser and affected product checks.
6. Contributors run the editable-source check with `npm run check:public-source`.
   Maintainers review new paths and regenerate the release member ledger during
   export. PR CI verifies immutable bytes against the published base revision,
   independently of the proposed changes. Never hand-edit old receipt hashes.

The inspection catalog includes source and test hashes. Changes to those files
require regeneration, even when a description remains identical. Public links
point to main for convenience; recorded hashes identify the documented basis.

## Delivery and release checklist

- [ ] Identify delivery scope: source, hosted website, installation channels,
      evidence snapshot, or a combination.
- [ ] Keep the affected support, methods, examples and known-issue scope current.
- [ ] Record applicable checks and any remaining limitation.
- [ ] Check the reviewed public-source member ledger and privacy boundary.
- [ ] For engine changes, use version synchronization and the existing stable /
      prerelease policy; do not publish a development build as stable.
- [ ] For stable installation releases, require qualified platform assets and
      installed-channel equivalence. Retry failed jobs only if retained artifacts
      and dependencies still have a valid shared basis.
- [ ] For a web change, assemble and verify the deployed pages and downloads.
- [ ] For evidence, publish a new immutable checkpoint and preserve older receipts.
- [ ] Link the delivered version, commit or snapshot to the original report.

Documentation-only changes do not need a new engine release. A calculation fix
needs an affected-version explanation; incompatible schema meaning needs explicit
migration guidance. Neither a GitHub commit nor a hosted update establishes that
npm/Python/Cargo users already have the change. See `DELIVERY_OPERATIONS.md`.

## Routine review

Regularly review new correctness reports, failed CI jobs and dependency changes.
Before release, reconcile capability output, documentation examples, known issues
and package qualification. After delivery, check the real installed/hosted path.
Keep workload and evidence-collection costs explicit. This document establishes a
procedure, not an unattended triage service or automatic publishing schedule.

## Public CI and private delivery scope

Public pull-request quality checks public workflow structure, the release matrix,
source privacy and core regressions. Private web-preflight and local channel timing
observations are checked in the delivery workspace, where those workflows and
measurements exist. They are not prerequisites for a public documentation change.
This separation does not qualify a new engine release or remove installation gates.

The narrowly scoped project-docs and recorded-model-evidence workflows run on
matching public changes. Full quality, private deployment and installation
publication retain their explicit existing triggers. Exact synthetic-fixture pins
allow only reviewed test bytes; an unexpected model file or changed fixture still
fails the privacy guard.
