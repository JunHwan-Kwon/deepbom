// Release 2.9.0 including immutable compatibility 0.58.39 measures 153.53 MiB.
// Reserve 256 KiB; preserve every per-file and startup limit.
// Optional self-contained MCP comparison worker adds 7.3 MiB raw; measured total 152.82 MiB. Initial-page and per-file limits are unchanged.
// Evidence-map v7 adds a 1,690,467-byte immutable index and the 0.58.33 crosswalk.
// Reserve 2 MiB for retained evidence; per-file and startup caps are unchanged.
// UX/Search v6 preserves earlier indexes and adds 1,682,668 bytes plus the 0.58.32 catalog.
// Measured 143.19 MiB; reserve 1.75 MiB, with per-file and startup caps unchanged.
// 2026-12-11 retains old Search assets and adds one 7,088,462-byte full-digest
// profile plus a 1,681,525-byte immutable index; reserve 8.5 MiB, per-file caps unchanged.
// Preserve prior search snapshots; the 2.8.2 lineage-v4 index adds 1,681,473 bytes.
// Preserve graph-v2 and append the conversion-aware multiscale graph-v3 index (+1.7 MiB).
// 2.8.0 retains earlier snapshots and adds 34 compressed graph profiles plus a 1.4 MiB index; measured 128.97 MiB.
// 2.7.0 paired-weight UI, schema, guide and immutable catalog: measured 125.45 MiB; add 256 KiB while preserving every per-asset limit.
// Four generated documentation pages, their navigation and search records add a bounded 128 KiB allowance.
// Measured 105.70 MiB after full-payload indexes and immutable 0.58.15; add 256 KiB, keep per-file/startup limits.
// Preserve compatibility 0.45.0 (~118 KiB) plus the expanded common WASM; total allowance +128 KiB.
import { existsSync } from "node:fs";
import path from "node:path";
import { collectFileSizes, formatBytes, mibToBytes } from "./size-utils.mjs";

const dist = path.resolve("dist");
// The public multi-format corpus accounts for 7.3 MiB of the deploy artifact.
// Keep a small explicit ceiling above the measured release instead of requiring
// deploy-time overrides that would make the budget non-reproducible.
// The compatibility snapshot, schema and standalone explorer add about 70 KiB.
// Retain a bounded 128 KiB increment; the 16 MiB per-file ceiling is unchanged.
// Conversational queries add 99,113 bytes to the widget bundle and 27,968
// bytes of shared query modules. Reserve a further 128 KiB for these features.
// Workflow navigation and reused weight visual encoders raise measured dist to
// 66.76 MiB; reserve 128 KiB. The per-file ceiling remains unchanged.
// Native/numerical schemas, views and preserved 0.3–0.11 compatibility archives
// add 604,459 bytes before the shared native engine and updated bundles.
// Measured dist is 67.45 MiB; allocate a bounded 768 KiB feature increment.
// Saved-report workspace, compiled schema validator and immutable 0.12–0.13.1
// catalogs add about 380 KiB; retain the existing per-file ceiling.
// Native model/report support and immutable 0.14–0.15 catalogs bring the
// measured 2.2.0 release to 71,323,627 bytes (68.02 MiB). Reserve 128 KiB
// above the previous total budget; keep the 16 MiB per-file limit unchanged.
// Snapshot/workflow modules, schemas, the 0.16 catalog and public review page
// bring the measured 2.3.0 artifact to 71,532,074 bytes (68.22 MiB).
// Reserve a bounded 256 KiB increment; preserve the 16 MiB per-file ceiling.
// Structure IDE, its shared editor and immutable 0.17–0.20 compatibility
// snapshots bring the measured Web artifact to 68.68 MiB. Allocate 384 KiB
// for this delivery; retain the 16 MiB per-file limit and explicit total gate.
// Orthogonal routing and immutable 0.21 catalog bring the artifact to 68.78 MiB.
// Reserve 128 KiB; the per-file cap is unchanged.
// Source hierarchy modules/schema and the immutable 0.22 catalog bring the
// measured release to 69.03 MiB. Reserve 256 KiB; initial scripts remain 2,475 gzip bytes.
// Portable numerical/evidence owners, HDF5 decoding and archived compatibility
// catalogs bring this development artifact to 85,192,073 bytes (81.25 MiB).
// The app reuses the copied HDF5 vendor module, eliminating a 5,594,575-byte
// duplicate. The ChatGPT audit worker remains self-contained by contract.
// Keep a bounded 81.5 MiB total and the unchanged 16 MiB per-file gate.
// Portable IR owners plus immutable 0.46–0.49 catalogs require a bounded 512 KiB increment.
// Preserve all runtime and per-file ceilings.
// Final immutable 0.54/0.55 catalogs and portable rules measure 86,135,852 bytes.
// Add 64 KiB to the total only; keep the 16 MiB per-file and startup limits.
// Release 2.5.0 retains the 0.56.0 and 0.57.0 catalogs and rebuilt companion WASM.
// Measured assembly is 82.29 MiB; add 128 KiB total while retaining all per-file/startup limits.
// Bilingual query guidance, widget navigation and immutable 0.57.1 total 82.57 MiB.
// Allocate 256 KiB; preserve the existing per-file and startup limits.
// Selection context, follow-up controls and the immutable 0.57.2 catalog bring
// measured dist to 86,714,220 bytes (82.70 MiB). Add a bounded 64 KiB;
// preserve the 16 MiB per-file and 2,475-byte gzip startup ceilings.
// Local exploration, shared hierarchy UI and immutable 0.57.3 measure 86882348 bytes.
// Add 128 KiB total; preserve per-file and startup ceilings.
// Public SPDX export and corrected document inventory add 6,426 bytes.
// Measured dist is 86,901,768 bytes; reserve 16 KiB, retaining per-file/startup caps.
// Exact artifact calculations and the appended immutable 0.57.4 catalog measure
// 87,032,570 bytes. Add 128 KiB total; preserve per-file and startup limits.
// Pinned ORT/BNB contracts, rebuilt WASM and immutable 0.57.5 measure
// 87,218,786 bytes. Add 192 KiB total; retain per-file and startup ceilings.
// Final 0.57.6 retains the immutable 0.57.5 snapshot: 87,348,362 bytes.
// Add 128 KiB total while preserving per-file and startup ceilings.
// SPDX 3.0.1, metadata preservation, standard-version guide and immutable 0.58.0
// snapshots (including the custom-license binding patch) bring measured dist to 83.71 MiB; retain the 16 MiB per-file ceiling.
// The exhaustive standard-field catalog and reproducible source evidence measure
// 85.78 MiB in dist. Allow 2 MiB more; keep per-file and startup ceilings unchanged.
// Unified 20-page docs shell, eight references and local section search: measured 86.12 MiB.
// Allocate 0.35 MiB; preserve per-file and pre-interaction startup ceilings.
// Offline standard validators (copied modules and lazy browser bundle), input docs,
// and immutable 0.58.2–0.58.4 catalogs and executed examples: measured below 90.05 MiB; startup/per-file caps unchanged.
// BOM integration pins validators for 1.4–1.6 and embeds them in both self-contained MCP apps.
// Measured assembled dist: 98.25 MiB; retain the 16 MiB per-file and startup limits.
// Full third-party terms and licensed authoring downloads measure 98.59 MiB.
// Reserve 128 KiB for these distribution notices; startup/per-file limits stay fixed.
// Immutable compatibility 0.58.6 adds 135,582 bytes; corrected engine/JS brings dist to 98.72 MiB.
// Add 160 KiB for preserved history; startup and per-file ceilings are unchanged.
// Immutable 0.58.7 adds about 133 KiB; reserve 160 KiB, keeping startup/per-file ceilings.
// Authoring panels bundle native validators for three standards; and retain immutable catalog history.
// The separate model evidence downloads add about 3.9 MiB; measured deploy 104.84 MiB.
// Preserve the 16 MiB per-file and unchanged startup budgets.
// Standard/Extended controls, compatibility 0.58.13 and the download-only catalog measure 105.33 MiB.
// Add 512 KiB total; full model BOMs stay on GitHub and the 16 MiB per-file gate remains.
// Search snapshot: 18.7 MB of lazy compressed profiles plus a 203 KB index; measured dist 124.91 MiB.
// Keep the existing per-file and pre-interaction limits.
// Shared Search import adapters and the generated entry index add 0.25 MiB; per-file limits stay fixed.
// Compute-neighborhood v2 adds a 2.04 MiB immutable, lazy search index.
// Measured dist: 157.91 MiB after immutable cross-format index v3; retain per-file and startup limits.
// The 2026-12-21 snapshot retains prior URLs and adds 2,147,379 compressed bytes.
// CI measures 162.21 MiB; allow 2.25 MiB more while retaining per-file/startup caps.
// The 2026-12-22 service-UX snapshot appends 2,439,266 compressed bytes while
// retaining earlier public snapshot URLs. CI measures 168.01 MiB; reserve 2.5 MiB
// total for this immutable history. Per-file and pre-interaction caps stay fixed.
// +1.5 MiB for downloadable real-model receipt and three-tool output evidence.
// Per-file and pre-interaction script budgets are unchanged.
// Model-page evidence, task context and static proportional bars: measured 170.04 MiB; +128 KiB total only, startup and per-file limits unchanged.
// Atlas, paired drift and compact retired-reference digests measure 170.32 MiB.
// Allow 256 KiB more total; keep startup and per-file limits unchanged.
// Offline Skill: one pinned npm archive plus its downloadable ZIP; measured 191.91 MiB.
// Legacy ZIP redirects, with startup and per-file limits unchanged.
// 2.9.6 retains compatibility 0.58.51; measured 196.14 MiB. Add 256 KiB total only.
const totalBudgetMiB = Number(process.env.DIST_BUDGET_MIB || 196.25);
const fileBudgetMiB = Number(process.env.DIST_FILE_BUDGET_MIB || 16);

if (!existsSync(dist)) {
  throw new Error("dist is missing. Run `npm run build:worker` before checking dist budget.");
}

const totalBudgetBytes = mibToBytes(totalBudgetMiB);
const fileBudgetBytes = mibToBytes(fileBudgetMiB);
const files = await collectFileSizes(dist);
const total = files.reduce((sum, file) => sum + file.bytes, 0);
const largest = [...files].sort((a, b) => b.bytes - a.bytes)[0];
const oversizedFiles = files.filter((file) => file.bytes > fileBudgetBytes).sort((a, b) => b.bytes - a.bytes);

if (total > totalBudgetBytes) {
  throw new Error(`dist budget exceeded: ${formatBytes(total)} > ${formatBytes(totalBudgetBytes)}. Set DIST_BUDGET_MIB to adjust intentionally.`);
}

if (oversizedFiles.length) {
  throw new Error(
    `dist per-file budget exceeded: ${oversizedFiles.map((file) => `${file.path}=${formatBytes(file.bytes)}`).join(", ")} > ${formatBytes(fileBudgetBytes)}. Set DIST_FILE_BUDGET_MIB to adjust intentionally.`,
  );
}

console.log(
  `Dist budget check passed (total ${formatBytes(total)} / ${formatBytes(totalBudgetBytes)}, largest ${largest ? `${largest.path} ${formatBytes(largest.bytes)}` : "n/a"} / ${formatBytes(fileBudgetBytes)}).`,
);
