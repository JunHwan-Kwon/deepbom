import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { skillRequirements, CONVERSATION_SKILL } from "./build-skill-archives.mjs";
import { readVersionContract } from "./version-contract.mjs";
import { buildAgentSkillFiles } from "../bin/deepbom-agent-skill.mjs";
import {
  AGENT_CONTRACT,
  AGENT_PLUGIN_VERSION,
  EVIDENCE_CONTRACT,
} from "../bin/deepbom-public-contract-versions.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const check = args.includes("--check");
const validateIndex = args.indexOf("--validate-release");
const releaseIndex = args.indexOf("--release");
const releaseVersion = validateIndex >= 0 ? requiredValue(validateIndex) : releaseIndex >= 0 ? requiredValue(releaseIndex) : "";
const contract = await readVersionContract(root, { releaseVersion });

if (validateIndex >= 0) {
  console.log(`Release ${contract.baseVersion} matches release/version.json.`);
  process.exit(0);
}

const published = JSON.parse(await readFile(path.join(root, "release/published-channels.json"), "utf8"));
const updates = new Map();
updates.set(`skills/${CONVERSATION_SKILL}/requirements.txt`, await skillRequirements(root));
await updateRegex("web/lib/public-product-contracts.js", /agent_contract: "deepbom\.agent_contract\.v\d+@[^;]+;/,
  `agent_contract: "${AGENT_CONTRACT.id}@${AGENT_CONTRACT.version};`);
await updateJson("package.json", (document) => ({ ...document, version: contract.npmVersion }));
await updateJson("server.json", (document) => {
  document.version = contract.npmVersion;
  for (const entry of document.packages || []) {
    if (entry.registryType === "npm" && entry.identifier === "deepbom") entry.version = contract.npmVersion;
  }
  return document;
});
await updateJson("plugin.json", (document) => ({ ...document, version: AGENT_PLUGIN_VERSION }));
await updateJson(".codex-plugin/plugin.json", (document) => ({ ...document, version: AGENT_PLUGIN_VERSION }));
await updateJson("pkg/package.json", (document) => ({ ...document, version: contract.npmVersion }));
await updateJson("package-lock.json", (document) => {
  document.version = contract.npmVersion;
  if (document.packages?.[""]) document.packages[""].version = contract.npmVersion;
  return document;
});
await updateTomlVersion("Cargo.toml", contract.cargoVersion);
await updateCargoLock("Cargo.lock", "tflite_wasm_audit", contract.cargoVersion);
await updateTomlVersion("channels/cargo/Cargo.toml", contract.cargoVersion);
await updateCargoLock("channels/cargo/Cargo.lock", "deepbom", contract.cargoVersion);
await updateTomlVersion("channels/python/pyproject.toml", contract.pythonVersion);
await updateRegex("channels/python/src/deepbom/__init__.py", /^__version__\s*=\s*"[^"]+"/m, `__version__ = "${contract.pythonVersion}"`);
await updateRegex("channels/container/Dockerfile", /^ARG DEEPBOM_VERSION=[^\r\n]+/m,
  `ARG DEEPBOM_VERSION=${contract.displayVersion}`);
await updateRegex("channels/container/README.md", /deepbom:\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?/g,
  `deepbom:${contract.displayVersion}`);
await updateRegex("channels/container/README.md", /--build-arg DEEPBOM_VERSION=\S+/g,
  `--build-arg DEEPBOM_VERSION=${contract.displayVersion}`);
await updateRegex("bin/deepbom.mjs", /const VERSION = typeof __DEEPBOM_RELEASE_VERSION__ === "string" \? __DEEPBOM_RELEASE_VERSION__ : "[^"]+";/,
  `const VERSION = typeof __DEEPBOM_RELEASE_VERSION__ === "string" ? __DEEPBOM_RELEASE_VERSION__ : "${contract.displayVersion}";`);
await updateRegex("web/lib/app-config.js", /^export const ANALYZER_SEMANTIC_VERSION\s*=\s*"[^"]+";/m,
  `export const ANALYZER_SEMANTIC_VERSION = "${contract.displayVersion}";`);
await updateRegex("web/index.html", /<meta name="deepbom-release" content="[^"]+"\s*\/>/,
  `<meta name="deepbom-release" content="${contract.displayVersion}" />`);
await updateRegex("web/about/index.html", /<meta name="deepbom-release" content="[^"]+"\s*\/?>/,
  `<meta name="deepbom-release" content="${contract.displayVersion}">`);
await updateRegex("web/index.html", /"softwareVersion":\s*"[^"]+"/,
  `"softwareVersion": "${contract.displayVersion}"`);
await updateRegex("web/for-agents/index.html", /deepbom@(?:&lt;verified-version&gt;|\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?)/g,
  `deepbom@${published.npm}`);
for (const file of ["web/for-agents/index.html", "web/claude/index.html", "docs/claude-app/README.md"]) {
  await updateRegex(file, /(?:channels-v|deepbom-)\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?/g,
    value => `${value.startsWith("channels-v") ? "channels-v" : "deepbom-"}${published.mcpb}`);
}
for (const relativePath of [
  "web/claude/index.html", "web/get-started/index.html",
  "web/guides/cli/index.html",
  "web/guides/quickstart/index.html",
  "web/guides/inspect-onnx-quantization/index.html",
  "web/guides/inspect-gguf-tensor-encodings/index.html",
  "web/guides/compare-model-artifacts/index.html",
]) await updateRegex(relativePath, /deepbom@\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?/g, `deepbom@${published.npm}`);
await updateRegex("web/guides/cli/index.html", /(<span data-cli-version>)[^<]+(<\/span>)/,
  (_match, open, close) => `${open}${contract.displayVersion}${close}`);
// Claude caches explicit plugin versions; an engine pin change needs a new version.
await updateJson("channels/claude-code/.claude-plugin/plugin.json", document => ({ ...document, version: published.npm }));
await updateJson("channels/claude-code/.mcp.json", document => {
  document.mcpServers.deepbom.args = ["-y", `deepbom@${published.npm}`, "mcp"];
  return document;
});
await updateRegex("docs/claude-remote/PORTAL_VALUES.md", /Prepared for engine \*\*[^*]+\*\*, Agent contract \*\*[^*]+\*\*/,
  `Prepared for engine **${contract.displayVersion}**, Agent contract **${AGENT_CONTRACT.version}**`);
await updateRegex("web/get-started/index.html", /(<strong data-npm-version>)[^<]+(<\/strong>)/, (_m,a,b)=>`${a}${published.npm}${b}`);
await updateRegex("web/get-started/index.html", /(03 \/ npm analyzer )\d+\.\d+\.\d+/, (_m,a)=>`${a}${published.npm}`);
await updateRegex("web/get-started/index.html", /cargo install deepbom --version \d+\.\d+\.\d+/g, `cargo install deepbom --version ${published.cargo}`);
// Keep the install links and their displayed versions tied to registry readback,
// including channels whose publication may lag the source release.
await updateRegex("web/get-started/index.html", /https:\/\/pypi\.org\/project\/deepbom\/\d+\.\d+\.\d+\//g,
  `https://pypi.org/project/deepbom/${published.python}/`);
await updateRegex("web/get-started/index.html", /https:\/\/crates\.io\/crates\/deepbom\/\d+\.\d+\.\d+/g,
  `https://crates.io/crates/deepbom/${published.cargo}`);
await updateRegex("web/get-started/index.html", /https:\/\/www\.npmjs\.com\/package\/deepbom\/v\/\d+\.\d+\.\d+/g,
  `https://www.npmjs.com/package/deepbom/v/${published.npm}`);
await updateRegex("web/get-started/index.html", /channels-v\d+\.\d+\.\d+\/deepbom-\d+\.\d+\.\d+\.mcpb/g,
  `channels-v${published.mcpb}/deepbom-${published.mcpb}.mcpb`);
await updateRegex("web/get-started/index.html", /deepbom\/releases\/tag\/channels-v\d+\.\d+\.\d+/g,
  `deepbom/releases/tag/channels-v${published.npm}`);
await updateRegex("web/get-started/index.html", /deepbom-\d+\.\d+\.\d+\.mcpb/g, `deepbom-${published.mcpb}.mcpb`);
await updateRegex("web/get-started/index.html", /channels-v\d+\.\d+\.\d+\/deepbom-\d+\.\d+\.\d+\.tgz/g,
  `channels-v${published.npm}/deepbom-${published.npm}.tgz`);
await updateRegex("web/get-started/index.html", /(Latest fixes · CLI and local MCP )\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.npm}`);
await updateRegex("web/get-started/index.html", /tflite_wasm_audit_bg-\d+\.\d+\.\d+\.wasm/g,
  `tflite_wasm_audit_bg-${published.cargo}.wasm`);
await updateRegex("web/get-started/index.html", /gguf_lineage-\d+\.\d+\.\d+\.wasm/g,
  `gguf_lineage-${published.cargo}.wasm`);
await updateRegex("web/get-started/index.html", /<time data-published-date datetime="[^"]+">[^<]+<\/time>/,
  `<time data-published-date datetime="${published.verified_at}">${new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }).format(new Date(`${published.verified_at}T00:00:00Z`))}</time>`);
await updateRegex("web/get-started/index.html", /(deepbom-desktop\/releases\/(?:tag|download)\/v)\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.desktop}`);
await updateRegex("web/get-started/index.html", /(DEEPBOM-Desktop-)\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.desktop}`);
await updateRegex("web/get-started/index.html", /(Desktop (?:<strong>)?)\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.desktop}`);
await updateRegex("web/get-started/index.html", /(<span data-desktop-engine>)[^<]+(<\/span>)/,
  (_m, before, after) => `${before}${published.desktop_engine}${after}`);
await updateRegex("web/get-started/index.html", /(deepbom-review(?:\/releases\/tag\/v|#v))\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.review}`);
await updateRegex("web/get-started/index.html", /(Review )\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.review}`);
for (const name of ["gemini", "antigravity"]) {
  await updateRegex("web/get-started/index.html", new RegExp(`(deepbom-${name}/releases/tag/v)\\d+\\.\\d+\\.\\d+`, "g"),
    (_m, before) => `${before}${published[name]}`);
}
await updateRegex("web/get-started/index.html", /(Extension )\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.gemini}`);
await updateRegex("web/get-started/index.html", /(plugin )\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.antigravity}`);
await updateRegex("web/get-started/index.html", /(bundles analyzer )\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.gemini_engine}`);
await updateRegex("web/get-started/index.html", /(archive includes analyzer )\d+\.\d+\.\d+/g,
  (_m, before) => `${before}${published.antigravity_engine}`);
await updateJson("docs/chatgpt-app/submission-profile.json", (document) => ({
  ...document,
  agent_contract: AGENT_CONTRACT,
  evidence_contract: EVIDENCE_CONTRACT,
  engine_version_at_validation: contract.displayVersion,
}));
await updateJson("docs/agent-evaluation/host-evaluation-cases.v1.json", (document) => ({
  ...document,
  version: AGENT_CONTRACT.version,
  agent_contract: AGENT_CONTRACT,
  evidence_contract: EVIDENCE_CONTRACT,
}));
await updateJson("docs/agent-evaluation/host-evaluation-run.template.json", (document) => ({
  ...document,
  agent_contract: AGENT_CONTRACT,
  evidence_contract: EVIDENCE_CONTRACT,
}));
await updateJson("docs/claude-remote/submission-profile.json", (document) => ({
  ...document,
  version: AGENT_CONTRACT.version,
  agent_contract: AGENT_CONTRACT,
  evidence_contract: EVIDENCE_CONTRACT,
  engine_version_at_validation: contract.displayVersion,
}));
await updateJson("docs/claude-app/submission-profile.json", (document) => ({
  ...document,
  version: contract.displayVersion,
  agent_contract: AGENT_CONTRACT,
  evidence_contract: EVIDENCE_CONTRACT,
  release_asset: `https://github.com/JunHwan-Kwon/deepbom/releases/download/channels-v${contract.displayVersion}/deepbom-${contract.displayVersion}.mcpb`,
}));
await updateRegex("docs/AGENT_DISTRIBUTION_OPERATIONS.md", /(?:channels-v|deepbom@|deepbom-)\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?/g,
  (value) => `${value.startsWith("channels-v") ? "channels-v" : value.startsWith("deepbom@") ? "deepbom@" : "deepbom-"}${value.startsWith("deepbom@") ? published.npm : published.mcpb}`);
await updateRegex("docs/AGENT_DISTRIBUTION_OPERATIONS.md", /the \d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)? CLI/g,
  `the ${contract.displayVersion} CLI`);
for (const relativePath of ["docs/PUBLIC_README.md", "channels/npm/README.md"]) {
  const installVersion = relativePath === "channels/npm/README.md" ? contract.npmVersion : published.npm;
  await updateRegex(relativePath, /deepbom@\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?/g, `deepbom@${installVersion}`);
  await updateRegex(relativePath, /deepbom-\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?\.mcpb/g, `deepbom-${relativePath === "docs/PUBLIC_README.md" ? published.mcpb : contract.displayVersion}.mcpb`);
}
for (const file of ["web/claude/index.html", "web/get-started/index.html", "docs/PUBLIC_README.md"]) {
  await updateRegex(file, /deepbom==[\w.-]+(?: --find-links [^\s<]+)?/g,
    `deepbom==${published.python}${published.python_find_links ? ` --find-links ${published.python_find_links}` : ""}`);
}
await updateRegex("skills/deepbom-model-evidence/references/procedures.md", /published engine [\w.-]+/g, `published engine ${published.npm}`);
updates.set("channels/claude-code/skills/deepbom/references/procedures.md", updates.get("skills/deepbom-model-evidence/references/procedures.md"));
await updateRegex("skills/deepbom-model-evidence/SKILL.md", /deepbom==\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?/g, `deepbom==${published.python_release ?? published.python}`);
const pythonReleaseTag = published.python_release_tag ?? `python-v${published.python_release ?? published.python}`;
await updateRegex("skills/deepbom-model-evidence/SKILL.md", /expanded_assets\/(?:python|channels)-v[\w.-]+/g, `expanded_assets/${pythonReleaseTag}`);
for (const file of ["web/get-started/index.html", "docs/PUBLIC_README.md"]) {
  if (file.endsWith(".html")) await updateRegex(file, /(?:python|channels)-v[\w.-]+(?=">Verified Python wheels)/g, pythonReleaseTag);
  else await updateRegex(file, /(\[verified GitHub wheels\]\(https:\/\/github.com\/JunHwan-Kwon\/deepbom\/releases\/tag\/)(?:python|channels)-v[\w.-]+/gi, (_m, prefix) => prefix + pythonReleaseTag);
}
await updateRegex("examples/expected-output/gpu-partition-probe.human.txt", /^DEEPBOM\s+\S+\s+deployment-artifact audit/m,
  `DEEPBOM ${contract.displayVersion} deployment-artifact audit`);
for (const [relativePath, content] of buildAgentSkillFiles()) {
  updates.set(`skills/deepbom/${relativePath}`, content);
}

const drift = [];
for (const [relativePath, next] of updates) {
  const current = await readFile(path.join(root, relativePath), "utf8");
  if (current === next) continue;
  drift.push(relativePath);
  if (!check) await writeFile(path.join(root, relativePath), next, "utf8");
}
if (check && drift.length) throw new Error(`Version drift from release/version.json: ${drift.join(", ")}`);
console.log(`${check ? "Verified" : "Synchronized"} ${contract.displayVersion} (${contract.channel}); ${drift.length} file(s) ${check ? "differ" : "updated"}.`);

function requiredValue(index) {
  const value = args[index + 1];
  if (!value || value.startsWith("--")) throw new Error(`${args[index]} requires an exact version.`);
  return value;
}

async function updateJson(relativePath, transform) {
  const document = JSON.parse(await readFile(path.join(root, relativePath), "utf8"));
  updates.set(relativePath, `${JSON.stringify(transform(document), null, 2)}\n`);
}

async function updateTomlVersion(relativePath, version) {
  await updateRegex(relativePath, /^version\s*=\s*"[^"]+"/m, `version = "${version}"`);
}

async function updateCargoLock(relativePath, packageName, version) {
  const source = await readFile(path.join(root, relativePath), "utf8");
  const escaped = packageName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`(\\[\\[package\\]\\]\\r?\\nname = "${escaped}"\\r?\\nversion = ")[^"]+(")`);
  if (!pattern.test(source)) throw new Error(`${relativePath} does not contain package ${packageName}.`);
  updates.set(relativePath, source.replace(pattern, `$1${version}$2`));
}

async function updateRegex(relativePath, pattern, replacement) {
  const source = updates.get(relativePath) ?? await readFile(path.join(root, relativePath), "utf8");
  if (!pattern.test(source)) throw new Error(`${relativePath} does not match the version contract pattern.`);
  updates.set(relativePath, source.replace(pattern, replacement));
}
