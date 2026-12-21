import path from "node:path";
import { fileURLToPath } from "node:url";
import { PUBLIC_CHECKS, PUBLIC_SMOKE_CHECKS, publicCheckTimeout } from "./public-development.mjs";
import { runNode } from "./run-utils.mjs";
const args = process.argv.slice(2);
if (args.some(arg => !["--list", "--smoke"].includes(arg))) throw new Error("Usage: npm test -- [--list] [--smoke]");
const checks = args.includes("--smoke") ? PUBLIC_SMOKE_CHECKS : PUBLIC_CHECKS;
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
if (args.includes("--list")) {
  for (const command of checks) console.log(command.join(" "));
} else {
  for (const [i, [script, ...flags]] of checks.entries()) {
    console.log("[public " + (i + 1) + "/" + checks.length + "] " + script);
    const started = performance.now();
    await runNode(script, flags, {
      cwd: root, timeoutMs: publicCheckTimeout(script, process.env.DEEPBOM_CHECK_TIMEOUT_MS),
    });
    console.log("  passed in " + ((performance.now() - started) / 1000).toFixed(1) + "s");
  }
  console.log("Public contributor checks passed (" + checks.length + " groups).");
}
