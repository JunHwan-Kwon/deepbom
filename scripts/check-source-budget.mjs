// Search history, mobile navigation, recoverable file errors and range summaries: +16 KiB runtime / +8 KiB regression checks; per-file limits unchanged.
// Model-page generator adds a bounded 16 KiB build-tool allowance; generated HTML stays out of source.
// Static model-page browser checks add a bounded 8 KiB verification allowance.
// Shared model presentation and catalog styles add a bounded 8 KiB runtime allowance.
// 2.9.2 retains immutable compatibility catalog 0.58.42 (+160 KiB docs only).
// Conversion profiles, policy/MCP delivery and regression coverage: measured runtime 15,135,214 bytes; preserve per-file caps.
// 2.8.3 retains two immutable compatibility snapshots and their review (+320 KiB docs); runtime and per-file caps unchanged.
// 2.8.2 retains two source-pinned compatibility snapshots and arithmetic/reproduction documentation (+400 KiB docs).
// 34 compact graph records, queue state and public pair receipts add bounded corpus evidence; model bytes are excluded.
// 2.8.0 adds graph search, full-value streaming metrics, declarations, bounded index collectors and regressions. Reserve 96 KiB runtime / 32 KiB tooling / 32 KiB checks; per-file caps unchanged.
// Retain the published 0.58.23 catalog and append the shared-parameter coverage correction as 0.58.24 (+160 KiB docs only).
// Paired-weight numerical, integration, MCP and browser regressions reserve 48 KiB of verification source.
// 2.7.0 adds ~70 KiB for paired weights, policies, Search UI and SDKs; one immutable catalog and receipt schema add ~160 KiB. Per-file ceilings remain unchanged.
// Full payload streaming, static checkpoint decoding and observed structure add ~90 KiB; retain per-file caps.
// Official model evidence adds a 413 KiB pinned manifest, bounded inspection tools,
// a small evaluation page and immutable 0.58.12 catalog. Per-file caps are unchanged.
// BOM integration adds a shared merge core/UI, MCP delivery and pinned 1.4–1.6 input validators.
// Measured before final catalog: runtime 13.88 MiB, generated 6.89 MiB; retain per-file ceilings.
import {
  addRuntimeSourceBytes,
  collectSourceFiles,
  formatBytes,
  kibToBytes,
  sourceTotals,
} from "./source-size-utils.mjs";

// Saved report import adds a 123 KiB generated validator and one immutable catalog snapshot.
// Budget history belongs in git/CHANGELOG; this executable keeps only current policy.
// Includes the optional common metadata/OMOP adapters and interactive workspace.
// Shared conversational workflow routing and weight query/plot projections add
// about 58 KiB; reserve a bounded 96 KiB increment without raising per-file caps.
// Native numerical transport and detailed views add ~65 KiB; allocate 128 KiB.
// Snapshot/context/evaluation owners and their bounded report adapters add ~80 KiB.
// Shared source hierarchy, bounded graph projection and export adapters add ~66 KiB.
// Portable kernels and the native Python SDK are now counted together. Python
// sources were previously omitted by the extension filter. Measured 2026-10-14:
// 14,150,649 runtime bytes, including 354,095 Python SDK bytes. Keep per-file caps.
// Portable ONNX/family validators replace host owners; measured 14,285,398 bytes.
// Reserve 66 KiB with unchanged per-file caps.
// Artifact declaration preservation and SPDX 3.0.1 add bounded owners and a version guide.
// Measured runtime 14,444,702 bytes; keep all per-file caps unchanged.
// Four guide pages and the downloadable inspection catalog add about 50 KiB of web source.
// Reserve 64 KiB for these documentation assets; keep every per-file ceiling unchanged.
// Search adds a bounded worker, tensor comparison core, local import and a standalone page (~70 KiB).
// Evidence-map UI and transfer/search controls: +24 KiB; per-file caps unchanged.
// ONNX correspondence contracts and shared lineage presentation: +32 KiB, measured 15,076,465 bytes; per-file caps unchanged.
// Cross-format geometry and empty-ranking UI add <8 KiB; per-file caps unchanged.
// Resolution groups, task declarations and feature presentation: measured 15,241,111 runtime bytes; +8 KiB.
// Stable input states and layout: measured 15,248,347 runtime bytes; +8 KiB, per-file caps unchanged.
// Recorded graph-attribute explanations and provenance-aware task search: +16 KiB.
// Shared search cards and identity-bound inspection facts: +8 KiB runtime, +40 KiB generated, +8 KiB tooling, +4 KiB checks; per-file limits unchanged.
// Shared conversion review and focused comparison UI add 32 KiB; downloaded JSON receipts are counted under documentation. Per-file caps stay unchanged.
// Storage-planned multi-procedure comparison and review export: +16 KiB runtime; numerical core and per-file caps unchanged.
const handwrittenRuntimeBudgetKiB = Number(process.env.HANDWRITTEN_RUNTIME_SOURCE_BUDGET_KIB || process.env.SOURCE_BUDGET_KIB || 15008);
// Schema-derived 1,900-field catalog adds about 1.8 MiB of generated, hash-pinned data.
// Handwritten runtime and per-file ceilings remain unchanged.
// Pinned offline BOM validators and the separate input support axis add ~1.7 MiB.
// Generated homepage discovery index (71 KiB), checked against the existing evidence catalogs.
// Source-bound task declarations add about 19 KiB to the generated discovery index.
const generatedRuntimeDataBudgetKiB = Number(process.env.GENERATED_RUNTIME_DATA_BUDGET_KIB || 7620);
// Includes the public connection contract, schema and OMOP usage guide.
// Includes the hash-addressed common-rule inventory (~138 KiB) and review report.
// Includes the immutable compatibility baseline and generated GitHub crosswalk.
// Native schemas, guides and immutable 0.3–0.11 crosswalk archives are retained.
// Preserve the immutable 0.12 compatibility snapshot (~61 KiB), diff schema and review.
// Common-flow review and two immutable 0.14 catalog snapshots add ~136 KiB.
// These are documentation/history, not additional runtime implementations.
// Retain the immutable 0.15.0 compatibility snapshot and channel/rule review.
// Adds strict workflow/family schemas, migration guide and immutable 0.16 catalog.
// Retain immutable 0.18–0.20 editor/synchronization snapshots (~88 KiB each).
// Retain the immutable 0.21 geometry-source snapshot (~88 KiB); reserve 96 KiB.
// Preserve the hierarchy schema/guide and immutable 0.22 compatibility snapshot.
// Immutable compatibility 0.23–0.44 archives and the new 120-trial CPU record
// raise measured documentation to 6,403,735 bytes. Preserve prior records;
// personal ignored reports are excluded and per-file caps remain unchanged.
// Add immutable 0.45.0 (~118 KiB) and execution-boundary documentation; per-file caps unchanged.
// Immutable 0.46–0.49 catalogs and portable IR ABI notes bring measured docs to
// 7,026,761 bytes (2026-10-20). Reserve 18 KiB; runtime and per-file caps stay unchanged.
// Preserve immutable 0.50–0.53 snapshots and ABI documentation: 7.20 MiB.
// Preserve the immutable 0.54/0.55 portable crosswalks (~114 KiB each); no per-file cap increase.
// Release 2.5.0 retains immutable 0.56.0 and 0.57.0 catalogs; measured docs 7.67 MiB.
// Reserve 128 KiB for this archive; runtime, per-file and calculation limits stay unchanged.
// Compatible query navigation retains one ~121 KiB immutable 0.57.1 source-binding snapshot.
// Retain 0.57.2–0.58.1 immutable catalogs; measured pre-snapshot docs 8,815,167 bytes.
// Preserve immutable 0.58.6 (135,582 bytes); measured docs 9.33 MiB. Add 160 KiB only to docs.
// Preserve immutable 0.58.7 for declaration observation protection; add 160 KiB only to docs.
// Retain the immutable 0.58.8–0.58.10 compatibility snapshots (about 384 KiB).
// Retain immutable 0.58.11 (about 128 KiB) and the Hugging Face input guide.
// Standard/Extended docs and two retained compatibility snapshots add a bounded 192 KiB allowance.
// Retain immutable compatibility 0.58.16 and its source-pinned index (+144 KiB).
// 0.58.17 adds one immutable compatibility snapshot; runtime file caps stay unchanged.
// Immutable 0.58.33 crosswalk and map guide: +256 KiB.
// Retain immutable 0.58.34 with ONNX contract and transform owners: +144 KiB docs.
// Append the 145 KiB immutable 0.58.37 snapshot; runtime and per-file caps are unchanged.
// Retain the 0.58.38–0.58.40 compatibility snapshots and 2.9.0 profile docs; measured 14.10 MiB.
// Include 566,403 bytes of downloadable example/run JSON and the 0.58.43 compatibility snapshot (+640 KiB docs).
const docsSourceBudgetKiB = Number(process.env.DOCS_SOURCE_BUDGET_KIB || 15476);
// Includes metadata tampering, cross-channel and browser regression checks.
// Workflow routing and weight-query regression coverage add a measured 18 KiB;
// reserve 32 KiB for tests and 16 KiB for the expanded review contract snapshot.
// Adds schema/source closure and browser snapshot-integrity regression checks.
// Source hierarchy, exact port conservation and browser/export regression coverage.
// Include Python regression checks: measured 4,446,256 verification bytes.
// Documentation link/anchor, source-digest, search and mobile regressions add ~10 KiB.
// Hugging Face ONNX worker cancellation and browser-thread regression checks add ~2 KiB.
// New lossless-export, browser-download and independent receipt checks add a bounded 32 KiB.
// Browser usability regression and anonymous usage-storage checks add 16 KiB.
// Includes executable expiry, conformance-tamper and input-domain regressions (~7 KiB).
// Keyboard, transfer, history and map regression coverage: +16 KiB.
// Malformed-receipt, ONNX-transform and browser regressions: +32 KiB.
// Entry search privacy, mobile layout and navigation regression coverage.
// Resolution, exact-variant grouping, task and network-recovery regressions: +8 KiB verification.
// Reserve 4 KiB for analyzed-control themes and cross-version worker regressions.
// Shared review and source-category regression checks: +8 KiB verification.
// Procedure applicability, complete/partial outcomes and per-procedure browser export regressions: +8 KiB.
const verificationSourceBudgetKiB = Number(process.env.VERIFICATION_SOURCE_BUDGET_KIB || 4944);
// Includes the reproducible Provenance IR schema generator.
// Includes the shared scalar registry/generator and reviewed duplicate exceptions.
// Retains the four measured 2.0.0 delivery observations alongside prior releases.
// Includes the 9.4 KiB pinned historical ChatGPT contract fixture.
// Native schema generation and channel/integration guides; local ignored studies
// are excluded by source-size-utils rather than inflating the product allowance.
// Python fixture/benchmark tooling is now included: measured 2,263,671 bytes.
// Offline standard-field generator, official cardinality refreshers and support mappings: +64 KiB.
// Authoring skill, streaming manifest and reproducible demo: measured 2,382,711 bytes.
// Reserve 16 KiB for tooling only; runtime and per-file caps are unchanged.
// Preserve full standard/dependency license notices plus their generator.
// Measured development sources: 2,450,240 bytes; add 64 KiB, retain runtime caps.
// Model history and per-model BOM tooling: measured 2,542,509 bytes.
// Reserve 32 KiB for development tools; runtime and distribution caps are unchanged.
// Cache replay, variant generation and the standalone extractor add a bounded 32 KiB.
// Allow the append-only export entries for the qualified 2.8.2 reference sets.
// 2.8.3 retains five measured delivery observations (+4 KiB tooling records).
// Receipt-derived index coverage and dtype metadata: +4 KiB tooling.
// Shared GGUF release assets and license verification add bounded build tooling (+8 KiB).
// Includes reconstruction checks for toolchain-specific reference manifests.
// 2.9.2 adds 5,724 bytes of pinned file-size indexing and delivery records; reserve 8 KiB for tooling only.
// Shared contributor checks, public build boundary and bounded runner: +12 KiB tooling; runtime budgets unchanged.
// Model pages: hash-bound inspection/range projections and shared static rendering (+12 KiB build tooling; runtime limits unchanged).
const devToolingSourceBudgetKiB = Number(process.env.DEV_TOOLING_SOURCE_BUDGET_KIB || 2804);
const nativeToolingSourceBudgetKiB = Number(process.env.NATIVE_TOOLING_SOURCE_BUDGET_KIB || 256);
// Retained public evidence and regression fixtures: measured 597,068 bytes.
const corpusEvidenceSourceBudgetKiB = Number(process.env.CORPUS_EVIDENCE_SOURCE_BUDGET_KIB || 1840);
const runtimeFileBudgetKiB = Number(process.env.RUNTIME_SOURCE_FILE_BUDGET_KIB || 512);
// Common hierarchy summary/export wiring raises the shell from <310 to 310.1 KiB.
const appJsBudgetKiB = Number(process.env.APP_JS_BUDGET_KIB || 312);
const stylesCssBudgetKiB = Number(process.env.STYLES_CSS_BUDGET_KIB || 280);
const researchLabsCssBudgetKiB = Number(process.env.RESEARCH_LABS_CSS_BUDGET_KIB || 48);
const appShellCssBudgetKiB = Number(process.env.APP_SHELL_CSS_BUDGET_KIB || 64);
const deviceWorkspaceCssBudgetKiB = Number(process.env.DEVICE_WORKSPACE_CSS_BUDGET_KIB || 64);
const engineeringReportBudgetKiB = Number(process.env.ENGINEERING_REPORT_BUDGET_KIB || 352);
const rustLibBudgetKiB = Number(process.env.RUST_LIB_BUDGET_KIB || 420);
const privateRuntimeSourceBudgetKiB = Number(process.env.PRIVATE_RUNTIME_SOURCE_BUDGET_KIB || process.env.PRIVATE_SOURCE_BUDGET_KIB || 224);
const privateTestSourceBudgetKiB = Number(process.env.PRIVATE_TEST_SOURCE_BUDGET_KIB || 96);

const files = await addRuntimeSourceBytes(await collectSourceFiles());
const totals = sourceTotals(files);
const appJs = files.find((file) => file.path === "web/app.js");
const stylesCss = files.find((file) => file.path === "web/styles.css");
const researchLabsCss = files.find((file) => file.path === "web/research-labs.css");
const appShellCss = files.find((file) => file.path === "web/app-shell.css");
const deviceWorkspaceCss = files.find((file) => file.path === "web/device-workspace.css");
const engineeringReport = files.find((file) => file.path === "web/lib/report-engineering.js");
const rustLib = files.find((file) => file.path === "src/lib.rs");
const handwrittenRuntimeBudgetBytes = kibToBytes(handwrittenRuntimeBudgetKiB);
const generatedRuntimeDataBudgetBytes = kibToBytes(generatedRuntimeDataBudgetKiB);
const docsSourceBudgetBytes = kibToBytes(docsSourceBudgetKiB);
const verificationSourceBudgetBytes = kibToBytes(verificationSourceBudgetKiB);
const devToolingSourceBudgetBytes = kibToBytes(devToolingSourceBudgetKiB);
const nativeToolingSourceBudgetBytes = kibToBytes(nativeToolingSourceBudgetKiB);
const corpusEvidenceSourceBudgetBytes = kibToBytes(corpusEvidenceSourceBudgetKiB);
const runtimeFileBudgetBytes = kibToBytes(runtimeFileBudgetKiB);
const appJsBudgetBytes = kibToBytes(appJsBudgetKiB);
const stylesCssBudgetBytes = kibToBytes(stylesCssBudgetKiB);
const researchLabsCssBudgetBytes = kibToBytes(researchLabsCssBudgetKiB);
const appShellCssBudgetBytes = kibToBytes(appShellCssBudgetKiB);
const deviceWorkspaceCssBudgetBytes = kibToBytes(deviceWorkspaceCssBudgetKiB);
const engineeringReportBudgetBytes = kibToBytes(engineeringReportBudgetKiB);
const rustLibBudgetBytes = kibToBytes(rustLibBudgetKiB);
const privateRuntimeSourceBudgetBytes = kibToBytes(privateRuntimeSourceBudgetKiB);
const privateTestSourceBudgetBytes = kibToBytes(privateTestSourceBudgetKiB);
const runtimeFiles = files
  .filter((file) => file.runtimeSource && file.runtimeBytes > 0)
  .sort((a, b) => b.runtimeBytes - a.runtimeBytes);
const generatedRuntimeDataFiles = runtimeFiles.filter((file) => file.generatedRuntimeData);
const generatedRuntimeDataBytes = generatedRuntimeDataFiles.reduce((total, file) => total + file.runtimeBytes, 0);
const handwrittenRuntimeFiles = runtimeFiles.filter((file) => !file.generatedRuntimeData);
const oversizedRuntimeFiles = handwrittenRuntimeFiles.filter((file) => file.runtimeBytes > runtimeFileBudgetBytes);
const largestRuntimeFile = handwrittenRuntimeFiles[0];

if (totals.handwrittenRuntimeBytes > handwrittenRuntimeBudgetBytes) {
  throw new Error(`handwritten runtime source budget exceeded: ${formatBytes(totals.handwrittenRuntimeBytes)} > ${formatBytes(handwrittenRuntimeBudgetBytes)}. Split runtime responsibilities or set HANDWRITTEN_RUNTIME_SOURCE_BUDGET_KIB intentionally.`);
}
if (totals.generatedRuntimeDataBytes > generatedRuntimeDataBudgetBytes) {
  throw new Error(`generated pinned runtime-data budget exceeded: ${formatBytes(totals.generatedRuntimeDataBytes)} > ${formatBytes(generatedRuntimeDataBudgetBytes)}. Compact the generated rulepacks or set GENERATED_RUNTIME_DATA_BUDGET_KIB intentionally.`);
}
if (totals.docsBytes > docsSourceBudgetBytes) {
  throw new Error(`docs source budget exceeded: ${formatBytes(totals.docsBytes)} > ${formatBytes(docsSourceBudgetBytes)}. Set DOCS_SOURCE_BUDGET_KIB to adjust intentionally.`);
}
if (totals.verificationBytes > verificationSourceBudgetBytes) {
  throw new Error(`verification source budget exceeded: ${formatBytes(totals.verificationBytes)} > ${formatBytes(verificationSourceBudgetBytes)}. Split fixtures from executable checks or set VERIFICATION_SOURCE_BUDGET_KIB intentionally.`);
}
if (totals.devToolingBytes > devToolingSourceBudgetBytes) {
  throw new Error(`development tooling source budget exceeded: ${formatBytes(totals.devToolingBytes)} > ${formatBytes(devToolingSourceBudgetBytes)}. Split generator/build responsibilities or set DEV_TOOLING_SOURCE_BUDGET_KIB intentionally.`);
}
if (totals.nativeToolingBytes > nativeToolingSourceBudgetBytes) {
  throw new Error(`native tooling source budget exceeded: ${formatBytes(totals.nativeToolingBytes)} > ${formatBytes(nativeToolingSourceBudgetBytes)}. Split native collectors/instrumentation or set NATIVE_TOOLING_SOURCE_BUDGET_KIB intentionally.`);
}
if (totals.corpusEvidenceBytes > corpusEvidenceSourceBudgetBytes) {
  throw new Error(`corpus evidence source budget exceeded: ${formatBytes(totals.corpusEvidenceBytes)} > ${formatBytes(corpusEvidenceSourceBudgetBytes)}. Compact generated evidence or set CORPUS_EVIDENCE_SOURCE_BUDGET_KIB intentionally.`);
}
if (totals.privateRuntimeBytes > privateRuntimeSourceBudgetBytes) {
  throw new Error(`private optional runtime source budget exceeded: ${formatBytes(totals.privateRuntimeBytes)} > ${formatBytes(privateRuntimeSourceBudgetBytes)}. Split private modules or set PRIVATE_RUNTIME_SOURCE_BUDGET_KIB intentionally.`);
}
if (totals.privateTestBytes > privateTestSourceBudgetBytes) {
  throw new Error(`private optional test source budget exceeded: ${formatBytes(totals.privateTestBytes)} > ${formatBytes(privateTestSourceBudgetBytes)}. Split private tests or set PRIVATE_TEST_SOURCE_BUDGET_KIB intentionally.`);
}
if (oversizedRuntimeFiles.length) {
  throw new Error(
    `runtime source file budget exceeded: ${oversizedRuntimeFiles.map((file) => `${file.path}=${formatBytes(file.runtimeBytes)}`).join(", ")} > ${formatBytes(runtimeFileBudgetBytes)}. Split large runtime modules or set RUNTIME_SOURCE_FILE_BUDGET_KIB intentionally.`,
  );
}
if (!appJs) throw new Error("web/app.js is missing from source budget scan.");
if (appJs.bytes > appJsBudgetBytes) {
  throw new Error(`web/app.js budget exceeded: ${formatBytes(appJs.bytes)} > ${formatBytes(appJsBudgetBytes)}. Split browser code or set APP_JS_BUDGET_KIB intentionally.`);
}
for (const [file, budgetBytes, environmentName, responsibility] of [
  [stylesCss, stylesCssBudgetBytes, "STYLES_CSS_BUDGET_KIB", "visual domains"],
  [researchLabsCss, researchLabsCssBudgetBytes, "RESEARCH_LABS_CSS_BUDGET_KIB", "research-lab visual domains"],
  [appShellCss, appShellCssBudgetBytes, "APP_SHELL_CSS_BUDGET_KIB", "application shell and access-control visual domains"],
  [deviceWorkspaceCss, deviceWorkspaceCssBudgetBytes, "DEVICE_WORKSPACE_CSS_BUDGET_KIB", "device benchmark and audit-control visual domains"],
  [engineeringReport, engineeringReportBudgetBytes, "ENGINEERING_REPORT_BUDGET_KIB", "format-specific report assembly"],
  [rustLib, rustLibBudgetBytes, "RUST_LIB_BUDGET_KIB", "Rust analysis ownership"],
]) {
  if (!file) throw new Error(`Expected budgeted source file is missing for ${environmentName}.`);
  if (file.bytes > budgetBytes) {
    throw new Error(`${file.path} budget exceeded: ${formatBytes(file.bytes)} > ${formatBytes(budgetBytes)}. Split ${responsibility} or set ${environmentName} intentionally.`);
  }
}

console.log(
  `Source budget check passed (handwritten runtime ${formatBytes(totals.handwrittenRuntimeBytes)} / ${formatBytes(handwrittenRuntimeBudgetBytes)}, generated pinned runtime data ${formatBytes(generatedRuntimeDataBytes)} / ${formatBytes(generatedRuntimeDataBudgetBytes)}, verification ${formatBytes(totals.verificationBytes)} / ${formatBytes(verificationSourceBudgetBytes)}, development tooling ${formatBytes(totals.devToolingBytes)} / ${formatBytes(devToolingSourceBudgetBytes)}, docs ${formatBytes(totals.docsBytes)} / ${formatBytes(docsSourceBudgetBytes)}, corpus evidence ${formatBytes(totals.corpusEvidenceBytes)} / ${formatBytes(corpusEvidenceSourceBudgetBytes)}, native tooling ${formatBytes(totals.nativeToolingBytes)} / ${formatBytes(nativeToolingSourceBudgetBytes)}, private runtime ${formatBytes(totals.privateRuntimeBytes)} / ${formatBytes(privateRuntimeSourceBudgetBytes)}, private tests ${formatBytes(totals.privateTestBytes)} / ${formatBytes(privateTestSourceBudgetBytes)}, private total ${formatBytes(totals.privateBytes)}, total runtime ${formatBytes(totals.runtimeBytes)}, largest handwritten runtime file ${largestRuntimeFile ? `${largestRuntimeFile.path} ${formatBytes(largestRuntimeFile.runtimeBytes)}` : "n/a"} / ${formatBytes(runtimeFileBudgetBytes)}, web/app.js ${formatBytes(appJs.bytes)} / ${formatBytes(appJsBudgetBytes)}, web/styles.css ${formatBytes(stylesCss.bytes)} / ${formatBytes(stylesCssBudgetBytes)}, web/research-labs.css ${formatBytes(researchLabsCss.bytes)} / ${formatBytes(researchLabsCssBudgetBytes)}, web/app-shell.css ${formatBytes(appShellCss.bytes)} / ${formatBytes(appShellCssBudgetBytes)}, web/device-workspace.css ${formatBytes(deviceWorkspaceCss.bytes)} / ${formatBytes(deviceWorkspaceCssBudgetBytes)}, report-engineering.js ${formatBytes(engineeringReport.bytes)} / ${formatBytes(engineeringReportBudgetBytes)}, src/lib.rs ${formatBytes(rustLib.bytes)} / ${formatBytes(rustLibBudgetBytes)}).`,
);
