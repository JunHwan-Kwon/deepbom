// Distribution limits; historical budget decisions are retained in Git.
// 2.9.9 adds a 2.07 MiB, on-demand MCP reviewer Worker so embedded hosts can export the same records.
// The 2 MiB aggregate allowance increase covers this reviewed bundle; startup and per-file ceilings are unchanged.
// 2.10.0 adds on-demand lineage examples, a versioned compatibility snapshot, and library routes.
// Their measured increment is 0.56 MiB (202.34 to 202.90 MiB); allow 203 MiB total.
// Startup transfer and individual-file ceilings stay unchanged.
// 2.10.1 adds shared review attachments and a new compatibility snapshot.
// Measured distribution size is 203.11 MiB (0.21 MiB above 2.10.0).
// Allow 204 MiB aggregate; keep startup and 16 MiB per-file limits unchanged.
// Review projections retain every published compatibility snapshot byte-for-byte.
// Allow 205 MiB aggregate for the additional on-demand snapshot and reviewer code;
// initial-load and 16 MiB per-file budgets remain unchanged.
// 2.10.3 adds the public field-oracle execution record, four social cards and an immutable
// compatibility snapshot. Allow 206 MiB aggregate; startup and per-file limits remain unchanged.
import { existsSync } from "node:fs";
import path from "node:path";
import { collectFileSizes, formatBytes, mibToBytes } from "./size-utils.mjs";

const dist = path.resolve("dist");
const totalBudgetMiB = Number(process.env.DIST_BUDGET_MIB || 206);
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
