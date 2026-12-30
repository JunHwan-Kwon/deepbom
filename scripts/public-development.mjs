import { existsSync } from "node:fs";
import { readFile, readdir, lstat } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { formatChecks } from "./format-checks.mjs";
import { isCanonicalSourcePath, isPrivateSourcePath } from "./public-source-policy.mjs";

// One browser-independent contributor suite, shared by npm test and public CI.
export const PUBLIC_CHECKS = Object.freeze([
  ["scripts/check-public-development.mjs"],
  ["scripts/check-conversion-review.mjs"],
  ["scripts/check-webmcp.mjs"],
  ["scripts/check-model-atlas.mjs"],
  ["scripts/check-input-drift.mjs"],
  ["scripts/check-reference-example-retention.mjs"],
  ["scripts/check-development-tools.mjs"],
  ["scripts/check-web-imports.mjs"],
  ["scripts/generate-cli-docs.mjs", "--check"],
  ["scripts/check-public-product-contracts.mjs"],
  ["scripts/check-expected-output.mjs"],
  ["scripts/check-cli.mjs"],
  ["scripts/check-sdk.mjs"],
  ["scripts/check-mcp-server.mjs"],
  ["scripts/check-agent-native.mjs"],
  ["scripts/check-plugin-package.mjs"],
  ["scripts/check-host-agent-evaluation.mjs"],
  ["scripts/check-chatgpt-app-metadata.mjs"],
  ["scripts/check-claude-app-metadata.mjs"],
  ["scripts/check-claude-delivery.mjs"],
  ["scripts/check-external-review-ledger.mjs"],
  ["scripts/check-external-review-defect-gate.mjs"],
  ["scripts/check-finding-rule-registry.mjs"],
  ["scripts/check-cyclonedx-consumer-compatibility.mjs"],
  ["scripts/check-library-contracts.mjs"],
  ...formatChecks().map(command => command.split(/\s+/)),
].map(Object.freeze));

const SMOKE_SCRIPTS = new Set([
  "scripts/check-public-development.mjs", "scripts/check-development-tools.mjs",
  "scripts/check-web-imports.mjs", "scripts/check-public-product-contracts.mjs",
  "scripts/check-expected-output.mjs", "scripts/check-common-calculation-rules.mjs",
  "scripts/check-format-routing.mjs", "scripts/check-numerical-ir.mjs",
]);
export const PUBLIC_SMOKE_CHECKS = Object.freeze(PUBLIC_CHECKS.filter(([script]) => SMOKE_SCRIPTS.has(script)));

// CLI integration runs many real-file subprocesses, each independently bounded.
export function publicCheckTimeout(script, override) {
  const limit = Number(override ?? (script === "scripts/check-cli.mjs" ? 600000 : 300000));
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 2147483647) {
    throw new Error("DEEPBOM_CHECK_TIMEOUT_MS must be a positive bounded integer");
  }
  return limit;
}

export const PUBLIC_PACKAGE_OVERRIDES = Object.freeze({
  test: "node scripts/check-public.mjs",
  check: "node scripts/check-public.mjs",
  "check:public": "node scripts/check-public.mjs",
  "check:public-source": "node scripts/check-public-development.mjs",
  "check:smoke": "node scripts/check-public.mjs --smoke",
  "build:pages": "npm run build:web",
  "build:web": "node scripts/build-pages.mjs",
});

export function publicSourceDistribution(root) {
  return existsSync(path.join(root, "PUBLIC_SOURCE_MANIFEST.json"));
}

export function validatePublicMembers(files) {
  for (const file of files) {
    if (!isCanonicalSourcePath(file) || isPrivateSourcePath(file)) {
      throw new Error("Not a public source member: " + file);
    }
  }
}

export function packageCommandIssues(document, files) {
  const members = new Set(files), scripts = document.scripts || {}, issues = [];
  for (const [name, command] of Object.entries(scripts)) {
    for (const [, file] of command.matchAll(/(?:^|&&|\|\||;)\s*(?:node|python3?|bash)\s+((?:scripts|bin)\/[^\s;&|]+)/g)) {
      if (!members.has(file)) issues.push(name + " references missing " + file);
    }
    for (const [, nameOrFlag] of command.matchAll(/\bnpm\s+run\s+([^\s;&|]+)/g)) {
      if (!(nameOrFlag in scripts)) issues.push(name + " references missing npm script " + nameOrFlag);
    }
  }
  return issues;
}

const LOCAL_DIRECTORIES = new Set([".git", "node_modules", ".local-validation", "dist", "target", ".wrangler", "__pycache__"]);
export async function publicSourceMembers(root, directory = root) {
  if (directory === root && existsSync(path.join(root, ".git"))) {
    const files = execFileSync("git", ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
      { cwd: root, encoding: "utf8", maxBuffer: 32 * 1024 * 1024 }).split(String.fromCharCode(0)).filter(Boolean);
    const existing = [];
    for (const file of files) {
      try {
        if ((await lstat(path.join(root, file))).isSymbolicLink()) throw new Error("Public source must not contain symlinks: " + file);
        existing.push(file);
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
    }
    return existing;
  }
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const full = path.join(directory, entry.name);
    if (LOCAL_DIRECTORIES.has(entry.name)) continue;
    if (entry.isSymbolicLink()) throw new Error("Public source must not contain symlinks: " + full);
    if (entry.isDirectory()) files.push(...await publicSourceMembers(root, full));
    else if (entry.isFile()) files.push(path.relative(root, full).split(path.sep).join("/"));
  }
  return files;
}

export async function checkPublicDevelopment(root) {
  const document = JSON.parse(await readFile(path.join(root, "package.json"), "utf8"));
  const isPublic = publicSourceDistribution(root);
  const files = await publicSourceMembers(root);
  if (isPublic) {
    validatePublicMembers(files);
    if (document.license !== "Apache-2.0") throw new Error("Public package must retain its Apache-2.0 license");
    for (const [name, command] of Object.entries(PUBLIC_PACKAGE_OVERRIDES)) {
      if (document.scripts?.[name] !== command) throw new Error("Public development command drifted: " + name);
    }
  }
  const issues = packageCommandIssues(document, files);
  for (const [script] of PUBLIC_CHECKS) if (!files.includes(script)) issues.push("Missing public check: " + script);
  if (issues.length) throw new Error(issues.join("\n"));
  return { distribution: isPublic ? "public" : "source", files: files.length, checks: PUBLIC_CHECKS.length };
}
