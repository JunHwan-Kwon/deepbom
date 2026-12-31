import {standardizeSocialMetadata} from './site-social.mjs';
import {standardizeSiteHeader} from './site-header.mjs';
import { readFileSync } from "node:fs";
import { publicSourceDistribution, checkPublicDevelopment } from "./public-development.mjs";
import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { build, transform } from "esbuild";
import { readSwRuntimeCacheableSuffixes } from "./sw-utils.mjs";
import { hardenWasmFile } from "./wasm-binary-hardening.mjs";
import { writeBuildMetadata } from "./write-build-metadata.mjs";
import { buildCliCapabilities } from "../bin/deepbom-automation.mjs";
import { buildAgentCapabilities } from "../bin/deepbom-agent-contract.mjs";
import { runNode } from "./run-utils.mjs";
import { sitemapLastmod } from "./sitemap-lastmod.mjs";
import { buildModelPages } from "./build-model-pages.mjs";
import { buildDocumentation } from "./build-documentation.mjs";
import { buildSkillArchives } from "./build-skill-archives.mjs";
import { DOCUMENTATION_PAGES } from "../web/guides/docs-catalog.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, "dist");
const publicDistribution = publicSourceDistribution(root);
if (publicDistribution) await checkPublicDevelopment(root);
const packageDocument = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8"));
const publishedChannels = JSON.parse(readFileSync(path.join(root, "release/published-channels.json"), "utf8"));
const protectedDeepBomPackage = ["web", "protected", "deepbom", "pkg"];

const pkgRuntimeFiles = [
  "tflite_wasm_audit.js",
  "tflite_wasm_audit_bg.wasm",
  "gguf_lineage.wasm",
];
const deploymentExcludedWebFiles = [
  "samples/mobilenet_v1_025_224_float.tflite",
  "samples/sample_cnn_float.onnx",
  "protected/deepbom/pkg/deepbom_wasm.d.ts",
  "protected/deepbom/pkg/deepbom_wasm_bg.wasm.d.ts",
  "protected/deepbom/pkg/package.json",
];
const deploymentExcludedWebPatterns = [
  /^lib\/cyclonedx-(?:20|draft|perspective)(?:-|\.|$)/i,
  /^vendor\/jsonpath-rfc95\d+(?:\.|$)/i,
];

// Treat deploy assembly as the final WASM byte boundary. This second,
// idempotent pass prevents a late build-tool write from bypassing the earlier
// per-crate hardening step before metadata hashing and dist copying.
for (const relativePath of [
  "pkg/tflite_wasm_audit_bg.wasm",
  ...(!publicDistribution ? ["web/protected/deepbom/pkg/deepbom_wasm_bg.wasm"] : []),
]) hardenWasmFile(path.join(root, relativePath));

const buildMetadata = writeBuildMetadata({ publicDistribution });
await runNode("scripts/generate-cli-docs.mjs", ["--check"]);
await runNode("scripts/generate-inspection-reference.mjs", ["--check"]);
await runNode("scripts/generate-provenance-schema.mjs", ["--check"]);
await runNode("scripts/generate-model-hierarchy-schema.mjs", ["--check"]);
await runNode("scripts/generate-development-analysis-schema.mjs", ["--check"]);
await runNode("scripts/generate-evidence-ir-catalog.mjs", ["--check"]);
await runNode("scripts/check-evidence-compatibility.mjs");
await runNode("scripts/generate-bom-validators.mjs", ["--check"]);
await runNode("scripts/build-reviewer-resources.mjs", ["--check"]);
await runNode("scripts/build-report-examples.mjs", ["--check"]);
await runNode("scripts/generate-standard-field-support.mjs", ["--check"]);

await rm(dist, { recursive: true, force: true });
await mkdir(dist, { recursive: true });
await rm(path.join(root, "pkg", ".gitignore"), { force: true });
await rm(path.join(root, ...protectedDeepBomPackage, ".gitignore"), { force: true });

if(!publicDistribution)await runNode('scripts/build-private-ui.mjs');
await copyDir(path.join(root, "web"), path.join(dist, "web"));
await copyDir(path.join(root, "web", "about"), path.join(dist, "about"));
await rm(path.join(dist, "web", "about"), { recursive: true, force: true });
await copyDir(path.join(root, "web", "search"), path.join(dist, "search"));
await rm(path.join(dist, "web", "search"), { recursive: true, force: true });
await copyDir(path.join(root, "web", "evaluate"), path.join(dist, "evaluate"));
await copyDir(path.join(root, "web", "for-agents"), path.join(dist, "for-agents"));
await copyDir(path.join(root, "web", "get-started"), path.join(dist, "get-started"));
await copyDir(path.join(root, "web", "guides"), path.join(dist, "guides"));
await copyDir(path.join(root, "web", "reports"), path.join(dist, "reports"));
await copyDir(path.join(root, "web", "receipts"), path.join(dist, "receipts"));
await rm(path.join(dist, "web", "receipts"), {recursive:true, force:true});
for(const page of ["request","families","ledger","diff"]){await copyDir(path.join(root,"web",page),path.join(dist,page));await rm(path.join(dist,"web",page),{recursive:true,force:true});}

// The history page is canonical at /lineage/, while the existing MCP source
// modules retain their /web/lineage/ URLs and relative imports.
await mkdir(path.join(dist, "lineage"), {recursive:true});
await copyFile(path.join(root, "web", "lineage", "index.html"), path.join(dist, "lineage", "index.html"));
await rm(path.join(dist, "web", "lineage", "index.html"), {force:true});
await copyDir(path.join(root,"web","lineage","example"),path.join(dist,"lineage","example"));
await rm(path.join(dist,"web","lineage","example"),{recursive:true,force:true});
await rm(path.join(dist, "web", "evaluate"), { recursive: true, force: true });
await rm(path.join(dist, "web", "for-agents"), { recursive: true, force: true });
await rm(path.join(dist, "web", "get-started"), { recursive: true, force: true });
await rm(path.join(dist, "web", "guides"), { recursive: true, force: true });
await rm(path.join(dist, "web", "reports"), { recursive: true, force: true });
// Immutable derived model evidence, downloaded separately from the application.
await copyDir(path.join(root, "corpus", "major-model-evidence-2026-12-08"), path.join(dist, "evidence", "models", "2026-12-08"));
await buildDocumentation({ root, dist, buildMetadata, packageVersion: packageDocument.version });
const modelPages = await buildModelPages({ root, dist });
for (const file of deploymentExcludedWebFiles) {
  await rm(path.join(dist, "web", file), { force: true });
}
for (const file of await collectFiles(path.join(dist, "web"))) {
  const relative = path.relative(path.join(dist, "web"), file).replaceAll(path.sep, "/");
  if (deploymentExcludedWebPatterns.some((pattern) => pattern.test(relative))) await rm(file, { force: true });
}

for (const file of pkgRuntimeFiles) {
  await copyProjectFile(path.join("pkg", file));
}
await stripTypeSelfReference(path.join(dist, "pkg", "tflite_wasm_audit.js"));
if (!publicDistribution) await stripTypeSelfReference(path.join(dist, ...protectedDeepBomPackage, "deepbom_wasm.js"));

for (const suffix of readSwRuntimeCacheableSuffixes(path.join(root, "web", "sw.js"))) {
  const runtimeFile = runtimeFileFromNodeModulesSuffix(suffix);
  await copyRuntimeFile(runtimeFile.packageName, runtimeFile.packageRelative);
}
await copyRuntimeFile("h5wasm", "LICENSE.txt");

for (const file of [
  "search/index.html",
  "web/index.html",
  "web/medical.html",
  "web/app.js",
  "web/onnx.js",
  "web/sw.js",
  "web/lib/runtime-module-loader.js",
  "web/lib/hdf5-source.js",
]) {
  await rewriteNodeModulesPath(path.join(dist, file));
}
const applicationBundle = await bundleApplicationEntry();
for (const file of applicationBundle.outputFiles) await rewriteNodeModulesPath(file);
await appendServiceWorkerAssets(
  path.join(dist, "web", "sw.js"),
  applicationBundle.outputFiles.map((file) => `./${path.relative(path.join(dist, "web"), file).replaceAll(path.sep, "/")}`),
);
await stampServiceWorkerBuild(path.join(dist, "web", "sw.js"), buildMetadata.bundleContentSha256);
await bundleChatGptWidget();
await bundleLineagePanel();
await writeFile(path.join(dist,'search/lineage-worker.js'), "import '../mcp-lineage/worker.js';globalThis.__deepbomWorkerModuleUrl=new URL('../web/lib/lineage-worker.js',import.meta.url).href;\n");
await copyFile(
  path.join(root, "web", "chatgpt", "index.html"),
  path.join(dist, "chatgpt", "index.html"),
);
await copyFile(
  path.join(root, "web", "chatgpt", "deepbom-app-icon.svg"),
  path.join(dist, "chatgpt", "deepbom-app-icon.svg"),
);
await bundleClaudeWidget();
await copyFile(
  path.join(root, "web", "claude", "index.html"),
  path.join(dist, "claude", "index.html"),
);
await copyFile(
  path.join(root, "web", "chatgpt", "deepbom-app-icon.svg"),
  path.join(dist, "claude", "deepbom-app-icon.svg"),
);
await copyFile(path.join(root, "server.json"), path.join(dist, "server.json"));

await writeFile(path.join(dist, ".nojekyll"), "");
await mkdir(path.join(dist, ".well-known"), { recursive: true });
await copyFile(
  path.join(root, "web", ".well-known", "deepbom-signing-keys.json"),
  path.join(dist, ".well-known", "deepbom-signing-keys.json"),
);
await mkdir(path.join(dist, "schemas"), { recursive: true });
await copyFile(path.join(root, "docs", "schemas", "deepbom-model-hierarchy-v1.schema.json"), path.join(dist, "schemas", "deepbom-model-hierarchy-v1.schema.json"));
await copyFile(path.join(root, "docs", "schemas", "deepbom-development-analysis-v1.schema.json"), path.join(dist, "schemas", "deepbom-development-analysis-v1.schema.json"));
for (const name of ["deepbom-review-declarations-v2.schema.json", "deepbom-reviewer-record-v1.schema.json", "deepbom-receipt-chain-v1.schema.json", "deepbom-weight-lineage-v1.schema.json", "deepbom-bom-input-v1.schema.json", "deepbom-evidence-workflow-v1.schema.json", "deepbom-evidence-ir-v3.schema.json", "deepbom-model-ir-v1.schema.json", "deepbom-numerical-ir-v1.schema.json", "deepbom-weight-analysis-v1.schema.json", "deepbom-provenance-ir-v1.schema.json", "deepbom-evidence-ir-v1.schema.json", "deepbom-numerical-details-v1.schema.json", "deepbom-native-evidence-v1.schema.json", "deepbom-evidence-ir-v2.schema.json", "deepbom-optimization-report-v1.schema.json", "deepbom-optimization-diff-v1.schema.json", "deepbom-optimization-report-access-v1.schema.json"]) await copyFile(path.join(root, "docs", "schemas", name), path.join(dist, "schemas", name));
await copyFile(path.join(root, "docs", "evidence-ir", "catalog.json"), path.join(dist, "schemas", "evidence-ir-catalog.json"));
await copyFile(path.join(root, "docs", "evidence-ir", "native-catalog.json"), path.join(dist, "schemas", "native-evidence-catalog.json"));
await copyFile(path.join(root, "docs", "schemas", "deepbom-evidence-compatibility-v1.schema.json"), path.join(dist, "schemas", "deepbom-evidence-compatibility-v1.schema.json"));
await mkdir(path.join(dist, "schemas", "compatibility"), { recursive: true });
for (const name of await readdir(path.join(root, "docs", "evidence-ir", "compatibility"))) {
  if (name.endsWith(".json")) await copyFile(path.join(root, "docs", "evidence-ir", "compatibility", name), path.join(dist, "schemas", "compatibility", name));
}
await copyFile(
  path.join(root, "docs", "schemas", "deepbom-artifact-ir-v2.schema.json"),
  path.join(dist, "schemas", "deepbom-artifact-ir-v2.schema.json"),
);
// Every local schema advertised by the current compatibility catalog must be
// present in the actual deploy artifact, not only in the source checkout.
const compatibilityIndex = JSON.parse(await readFile(path.join(root, "docs", "evidence-ir", "compatibility", "index.json"), "utf8"));
const compatibilitySnapshot = JSON.parse(await readFile(path.join(root, "docs", "evidence-ir", "compatibility", `${compatibilityIndex.current}.json`), "utf8"));
for (const endpoint of compatibilitySnapshot.nodes) {
  if (!endpoint.json_schema) continue;
  const url = new URL(endpoint.json_schema);
  if (url.origin !== "https://deepbom.org" || !url.pathname.startsWith("/schemas/")) continue;
  const deployedSchema = path.join(dist, url.pathname.slice(1));
  if (!(await stat(deployedSchema)).isFile()) throw new Error(`Missing deployed schema for ${endpoint.id}: ${url.pathname}`);
}
await mkdir(path.join(dist, "skills", "deepbom"), { recursive: true });
await copyFile(
  path.join(root, "skills", "deepbom", "SKILL.md"),
  path.join(dist, "skills", "deepbom", "SKILL.md"),
);
await buildSkillArchives(root, dist);
await copyProjectFile("plugin.json");
await copyProjectFile("mcp.json");
const webIndexHtml = await readFile(path.join(dist, "web", "index.html"), "utf8");
await writeFile(path.join(dist, "index.html"), shellHtml(webIndexHtml));
const medicalShell = shellHtml(webIndexHtml, "Medical Evidence Workspace / DEEPBOM")
  .replace('</head>', '<meta name="robots" content="noindex"></head>')
  .replace(/(<main\b[^>]*>)/, '$1<section class="brief-section"><h2>Medical model evidence workspace</h2><p>Inspect or compare files for a SaMD / MDSW change review. Review the evidence scope before relying on outputs.</p><p><a href="/evaluate/regulatory/">Review scope and limits</a> · <a href="/guides/compare-model-artifacts/example/review">Open a public comparison record</a></p></section>');
await writeFile(path.join(dist, "medical.html"), medicalShell);

// Standalone report-verification page served at the clean URL /verify
await writeFile(path.join(dist, "verify.html"), await readFile(path.join(dist, "web", "verify.html"), "utf8"));

// Private-link gateway served at /test. It activates an expiring access grant,
// then redirects into the single canonical Workbench instead of cloning it.
// The private-link gateway is served by the Worker, not public static assets.
for (const page of ["privacy", "terms", "support"]) {
  await writeFile(path.join(dist, `${page}.html`), await readFile(path.join(dist, "web", "legal", `${page}.html`), "utf8"));
}

// SEO: robots.txt and sitemap.xml at domain root
const agentCapabilities = buildAgentCapabilities(buildCliCapabilities(packageDocument.version, {
  defaultTarget: "android_mid_a55",
  deltaTargets: ["android_mid_a55", "rpi4_a72", "x86_avx2", "wasm_simd"],
}), publishedChannels);
await writeFile(path.join(dist, "agent-capabilities.json"), `${JSON.stringify(agentCapabilities, null, 2)}\n`);
await writeFile(path.join(dist, "robots.txt"), [
  "User-agent: OAI-SearchBot",
  "Allow: /",
  "Disallow: /test",
  "",
  "User-agent: *",
  "Allow: /",
  "Disallow: /test",
  "",
  "Sitemap: https://deepbom.org/sitemap.xml",
  "",
  "# Plain-language entry points and the local-analysis boundary for assistants.",
  "# https://deepbom.org/llms.txt",
].join("\n") + "\n");
// An assistant that reaches this domain can read the linked data, but nothing
// tells it that the analysis runs on the reader's own machine and never in a
// hosted endpoint. State the entry points and that boundary in plain text.
await writeFile(path.join(dist, "llms.txt"), [
  "# DEEPBOM",
  "",
  "> DEEPBOM compares two model files and records what changed. It identifies each model",
  "> artifact by hash, records what its serialized contracts actually state, and",
  "> keeps static derivations, target assumptions, and imported runtime",
  "> observations separate so each claim carries its own evidence class.",
  "",
  "Analysis runs locally, in the reader's browser or CLI process. The ChatGPT",
  "integration also analyzes an authorized attachment inside its browser sandbox.",
  "The separate Claude remote MCP App requires an explicit file selection inside",
  "the app; it does not automatically read Claude attachments. The local Claude",
  "Desktop extension is the preferred path for confidential, large, or package artifacts.",
  "The remote MCP control plane serves tool metadata and validates the bounded",
  "result; it does not fetch or retain model bytes.",
  "",
  "About, capabilities and privacy: https://deepbom.org/about/",
  "Start at https://deepbom.org/ to search public evidence or inspect your own file.",
  "",
  "## Use cases",
  "",
  "Deployment review, optimization review, and release comparison share the same",
  "artifact analysis and evidence workflow. SaMD development is an application",
  "of that workflow: https://deepbom.org/evaluate/regulatory/#samd-deployment",
  "Technical artifact evidence does not establish clinical validity or regulatory approval.",
  "",
  "## Find a public model and its evidence",
  "",
  "Search https://deepbom.org/search/ for public model records, recorded inspection",
  "coverage and available CycloneDX/SPDX BOMs. Use https://deepbom.org/models/",
  "for readable, model-specific evidence pages with publisher and revision links.",
  "Machine-readable catalog: https://deepbom.org/web/data/discovery.json",
  "Join records by repository and revision. A structural profile is not a full",
  "payload inspection, and a similar model is not proof of parentage or license inheritance.",
  "These links browse existing public evidence; they do not run an analysis.",
  "",
  "## Claude model evidence Skill",
  "",
  "https://deepbom.org/claude/ explains conversation attachments, the browser MCP App,",
  "Desktop and Claude Code. The conversation Skill bundles the npm engine for offline use with Node.js 20+. Download: https://deepbom.org/skills/deepbom-model-evidence.zip",
  "The remote connector serves the same Skill through Skills over MCP. Uploaded ZIPs",
  "are copies; compatible connector hosts discover updated manifests on demand.",
  "Try: Compare these FP32 and INT8 ONNX files; Make a CycloneDX AI BOM for this TFLite model;",
  "What changed between these two model files? Conversation attachments run in Anthropic's",
  "workspace, not on the user's computer; they are not sent to a DEEPBOM service.",
  "",
  "## Command line",
  "",
  "Prefer a verified exact-version installation. The Agent Skill's",
  "`scripts/verify-deepbom.mjs` checks local candidates without contacting a",
  "registry. Its `--allow-download` fallback is explicit and may use npm.",
  "",
  "```",
  `npx -y deepbom@${publishedChannels.npm} capabilities --format agent-json`,
  `npx -y deepbom@${publishedChannels.npm} self-test --compact`,
  `npx -y deepbom@${publishedChannels.npm} audit model.tflite --summary`,
  `npx -y deepbom@${publishedChannels.npm} verify model.onnx --bom supplied.cdx.json --render markdown`,
  `npx -y deepbom@${publishedChannels.npm} contract capture model.onnx -o baseline.interface-contract.json`,
  `npx -y deepbom@${publishedChannels.npm} explain-rule <rule-id> --json`,
  "```",
  "",
  "Python facade:",
  "```python",
  "from deepbom import audit, tensors, verify_bom, capture_contract",
  "result = audit(\"model.onnx\")",
  "```",
  "",
  `For tool-call access instead of shell invocation, \`npx -y deepbom@${publishedChannels.npm} mcp\` speaks the`,
  "Model Context Protocol over stdio and exposes `deepbom_capabilities`,",
  "`deepbom_audit`, `deepbom_diff`, and `deepbom_explain_rule`. It runs locally",
  "on the same terms. A plain chat without shell or local MCP access cannot run",
  "local-file analysis. A connected DEEPBOM ChatGPT plugin can analyze one",
  "authorized attachment in its browser sandbox and return a bounded result.",
  "Remote MCP endpoint: https://deepbom.org/mcp",
  "Claude remote host-test endpoint: https://deepbom.org/mcp/claude",
  "",
  "Formats: .tflite, .onnx, .gguf, .safetensors, .mlmodel, .pte, .ptd.",
  "Outputs in the current source: analysis JSON, evidence envelope, CycloneDX 1.7, SPDX 2.3, SPDX 3.0.1 JSON-LD, SARIF 2.1.0. Check installed capabilities for a downloaded package.",
  "Exit codes: 0 pass, 1 invocation or analysis failure, 2 policy or verification",
  "block, 3 incomplete verification binding, 4 independently supplied artifact",
  "SHA-256 mismatch.",
  "",
  "## Reading a result",
  "",
  "Findings carry three distinct kinds and must not be merged. `artifact_defect`",
  "is a problem in the artifact. `caution` is something a reviewer should look",
  "at. `evidence_gap` is a claim the artifact cannot settle on its own, such as",
  "runtime placement or measured latency; it is not a defect, and closing it",
  "needs an imported runtime, lineage, or build-evidence document. The browser",
  "review summary reports the same group under the field name",
  "`evidence_needed`. Static output never establishes executed accelerator",
  "assignment, latency, energy, accuracy, or device fit.",
  "",
  "## Pages",
  "",
  "- [Workspace](https://deepbom.org/): browser-local audit of one artifact",
  "- [Downloads and setup](https://deepbom.org/get-started/): Windows, macOS, Linux, CLI installation, and AI connections with availability status",
  "- [CLI Handbook](https://deepbom.org/guides/cli/): practical audit, export, visualization, diff, verification, CI, batch, and local MCP workflows",
  "- [CLI command reference](https://deepbom.org/guides/cli/reference/): executable-generated command inventory, output contracts, and complete option help",
  "- [AI agent setup](https://deepbom.org/for-agents/): local Agent Skill, npx, and stdio MCP paths",
  "- [ChatGPT integration](https://deepbom.org/chatgpt/): attached-file analysis in the ChatGPT browser sandbox",
  "- [Claude integration](https://deepbom.org/claude/): Python conversation Skill, local Desktop and Claude Code, and browser MCP App",
  "- [Documentation](https://deepbom.org/guides/): shared navigation and local full-text search across contracts, calculations, standards, CLI/SDK and practical guides",
  "- [Formats and extraction](https://deepbom.org/guides/reference/formats/): source facts, package closure and explicit unsupported scope",
  "- [Calculation contracts](https://deepbom.org/guides/reference/calculations/): exact counts, partial MAC totals, logical bytes and numerical boundaries",
  "- [Export contracts](https://deepbom.org/guides/reference/exports/): CycloneDX and SPDX output scope, preserved evidence and AI-profile requirements",
  "- [Documentation versions](https://deepbom.org/guides/reference/versions/): independent package, build, IR, method, catalog and standard identities",
  "- [Evidence IR](https://deepbom.org/guides/evidence-ir/): common IR family, schemas, compatibility and evidence boundaries",
  "- [BOM standard versions](https://deepbom.org/guides/evidence-ir/standards/): 1,900 schema-derived CycloneDX 1.7 and SPDX 2.3 / 3.0.1 fields, support status, normative conditions, output paths and executed examples",
  "- [Compatibility explorer](https://deepbom.org/guides/evidence-ir/compatibility/): versioned input-to-IR and IR-to-output mappings, schemas and implementation references",
  "- [Model Search](https://deepbom.org/search/): compare tensor structures, declared relationships and catalog-scoped structural spread; private inputs stay local",
  "- [Evaluate DEEPBOM](https://deepbom.org/evaluate/): choose an engineering, quality, or regulatory evaluation brief",
  "- [Regulatory brief](https://deepbom.org/evaluate/regulatory/): what the records can support in a controlled process, and where they stop",
  "- [Quality brief](https://deepbom.org/evaluate/quality/): validating an installed analyzer before relying on it",
  "- [Engineering brief](https://deepbom.org/evaluate/engineering/): architecture, CI entry point, and what it will not infer",
  "- [Receipt and evidence reviewer](https://deepbom.org/receipts/): local inventories, technical attachments and ordered receipt continuity; supplied declarations and organizational decisions remain separate",
  "- [Report verifier](https://deepbom.org/verify): check a generated report against its artifact",
  "",
  "- Public model evidence: https://deepbom.org/models/",
  "",
  "## Project",
  "",
  "- Source: https://github.com/JunHwan-Kwon/deepbom (Apache-2.0)",
  "- Record: https://doi.org/10.5281/zenodo.21834508",
  "- Author: Jun-Hwan Kwon, Ph.D. (ORCID 0000-0002-6464-3895)",
  "- Agent skill file: https://deepbom.org/skills/deepbom/SKILL.md",
  `- Claude Desktop extension: https://github.com/JunHwan-Kwon/deepbom/releases/download/channels-v${publishedChannels.mcpb}/deepbom-${publishedChannels.mcpb}.mcpb`,
  "",
].join("\n"));
await writeFile(path.join(dist, "sitemap.xml"), [
  '<?xml version="1.0" encoding="UTF-8"?>',
  '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
  "  <url>",
  "    <loc>https://deepbom.org/</loc>",
  ...sitemapLastmod("web/index.html", { cwd: root }),
  "  </url>",
  "  <url>",
  "    <loc>https://deepbom.org/about/</loc>",
  ...sitemapLastmod("web/about/index.html", { cwd: root }),
  "  </url>",
  "  <url>",
  "    <loc>https://deepbom.org/search/</loc>",
  ...sitemapLastmod("web/search/index.html", { cwd: root }),
  "  </url>",
  "  <url>",
  "    <loc>https://deepbom.org/get-started/</loc>",
  ...sitemapLastmod("web/get-started/index.html", { cwd: root }),
  "  </url>",
  "  <url>",
  "    <loc>https://deepbom.org/for-agents/</loc>",
  ...sitemapLastmod("web/for-agents/index.html", { cwd: root }),
  "  </url>",
  "  <url>",
  "    <loc>https://deepbom.org/chatgpt/</loc>",
  ...sitemapLastmod("web/chatgpt/index.html", { cwd: root }),
  "  </url>",
  "  <url>",
  "    <loc>https://deepbom.org/claude/</loc>",
  ...sitemapLastmod("web/claude/index.html", { cwd: root }),
  "  </url>",
  ...DOCUMENTATION_PAGES.flatMap((guide) => [
    "  <url>",
    `    <loc>https://deepbom.org${guide.path}</loc>`,
    ...sitemapLastmod(`web${guide.path}index.html`, { cwd: root }),
    "  </url>",
  ]),
  ...["privacy", "terms", "support"].flatMap((page) => [
    "  <url>",
    `    <loc>https://deepbom.org/${page}</loc>`,
    ...sitemapLastmod(`web/legal/${page}.html`, { cwd: root }),
    "  </url>",
  ]),
  "  <url>",
  "    <loc>https://deepbom.org/evaluate/</loc>",
  ...sitemapLastmod("web/evaluate/index.html", { cwd: root }),
  "  </url>",
  ...["/guides/compare-model-artifacts/example/review", "/reports/evidence/", "/reports/optimization/", "/receipts/", "/receipts/spec/", "/lineage/", "/request/", "/families/", "/ledger/", "/diff/", "/lineage/example/"].flatMap(url=>["  <url>",`    <loc>https://deepbom.org${url}</loc>`,...sitemapLastmod(`web${url.endsWith('/')?url+'index.html':url+'.html'}`,{cwd:root}),"  </url>"]),
  ...["regulatory", "quality", "engineering"].flatMap((brief) => [
    "  <url>",
    `    <loc>https://deepbom.org/evaluate/${brief}/</loc>`,
    ...sitemapLastmod(`web/evaluate/${brief}/index.html`, { cwd: root }),
    "  </url>",
  ]),
  ...modelPages.filter(page => page.indexable).flatMap(page => ["  <url>", `    <loc>https://deepbom.org${page.url}</loc>`, ...(page.lastmod?[`    <lastmod>${page.lastmod}</lastmod>`]:[]), "  </url>"]),
  "</urlset>",
].join("\n") + "\n");

// Public files are served asset-first so they do not consume Worker
// invocations. Preserve the response hardening that used to be applied by the
// catch-all Worker route through Cloudflare Static Assets' `_headers` file.
for (const file of (await collectFiles(dist)).filter(file=>file.endsWith('.html'))) {
  const html=await readFile(file,'utf8'), updated=standardizeSocialMetadata(standardizeSiteHeader(html),{canonicalFallback:'https://deepbom.org/'+path.relative(dist,file).split(path.sep).join('/').replace(/index\.html$/,'')});
  if(/<head[\s>]/i.test(updated)&&(!updated.includes('property="og:image"')||!updated.includes('name="twitter:card"')))throw Error('Missing public social metadata: '+file);
  if(updated!==html)await writeFile(file,updated);
}
await writeCloudflareStaticAssetHeaders();

const customDomain = process.env.CUSTOM_DOMAIN?.trim();
if (customDomain) {
  await writeFile(path.join(dist, "CNAME"), `${customDomain}\n`);
}

const deploymentHardening = await minifyProjectAssets(dist);
await runNode("scripts/check-documentation.mjs");
const frontendDelivery = await measureFrontendDelivery();
await writeFile(
  path.join(dist, "deployment-hardening.json"),
  `${JSON.stringify(deploymentHardening, null, 2)}\n`,
);
await writeFile(
  path.join(dist, "frontend-delivery.json"),
  `${JSON.stringify(frontendDelivery, null, 2)}\n`,
);

// Verify the release manifest while generated WASM bytes still match the
// source tree. The formal-build wrapper restores tracked artifacts afterward.
await import("./check-build-metadata.mjs?build-pages-verification");

console.log(
  `Static deploy artifact ready: ${dist} `
  + `(${deploymentHardening.javascript_files} project JS and ${deploymentHardening.css_files} CSS files minified; `
  + `${frontendDelivery.pre_interaction.javascript_requests} pre-interaction JS requests / ${frontendDelivery.pre_interaction.gzip_bytes} gzip bytes).`,
);

async function bundleApplicationEntry() {
  // The HDF5 browser module already includes its WASM bytes and is copied into
  // vendor/. Do not embed a second multi-megabyte copy in application chunks.
  // Resolve relative to each emitted chunk, preserving subdirectory hosting.
  const hdf5Marker = "__deepbom_hdf5_browser_module__";
  const assetRootMarker = "__deepbom_browser_asset_root__";
  const result = await build({
    absWorkingDir: root,
    entryPoints: ["web/app.js"],
    define: { __DEEPBOM_BROWSER_ASSET_ROOT__: JSON.stringify(assetRootMarker) },
    outdir: path.join(dist, "web"),
    outbase: "web",
    entryNames: "[name].bundle",
    chunkNames: "chunks/[name]-[hash]",
    assetNames: "chunks/[name]-[hash]",
    bundle: true,
    plugins: [{name:"shared-hdf5-browser-asset", setup(build) {
      build.onResolve({filter:/h5wasm\/dist\/esm\/hdf5_hl\.js$/}, () => ({path:hdf5Marker,external:true}));
    }}],
    charset: "ascii",
    external: [
      "../pkg/*",
      "@litertjs/*",
      "onnxruntime-web/*",
    ],
    format: "esm",
    legalComments: "none",
    metafile: true,
    minify: true,
    platform: "browser",
    sourcemap: false,
    splitting: true,
    target: "es2022",
    write: true,
  });
  const outputFiles = Object.keys(result.metafile.outputs)
    .filter((file) => file.endsWith(".js"))
    .map((file) => path.resolve(root, file))
    .sort();
  const entry = path.join(dist, "web", "app.bundle.js");
  if (!outputFiles.includes(entry)) throw new Error("esbuild did not emit dist/web/app.bundle.js.");
  for (const file of outputFiles) {
    let code = await readFile(file, "utf8");
    const assetRoot = path.relative(path.dirname(file), path.join(dist, "web")).replaceAll(path.sep, "/");
    code = code.replaceAll(JSON.stringify(assetRootMarker), JSON.stringify(assetRoot ? assetRoot + "/" : "./"));
    if (!code.includes(hdf5Marker)) { await writeFile(file, code); continue; }
    let relative = path.relative(path.dirname(file), path.join(dist,"vendor/h5wasm/dist/esm/hdf5_hl.js")).replaceAll(path.sep,"/");
    if (!relative.startsWith(".")) relative = "./" + relative;
    await writeFile(file, code.replaceAll(JSON.stringify(hdf5Marker), JSON.stringify(relative)));
  }
  await writeFile(path.join(dist, "web", "app.js"), 'export * from "./app.bundle.js";\n');
  return { outputFiles };
}

async function bundleChatGptWidget() {
  const outdir = path.join(dist, "chatgpt");
  await mkdir(outdir, { recursive: true });
  const result = await build({
    absWorkingDir: root,
    entryPoints: ["web/chatgpt/deepbom-widget.js"],
    outfile: path.join(outdir, "deepbom-widget.js"),
    bundle: true,
    charset: "ascii",
    format: "esm",
    legalComments: "none",
    metafile: true,
    minify: true,
    platform: "browser",
    sourcemap: false,
    target: "es2022",
    write: true,
  });
  const workerResult = await build({
    absWorkingDir: root,
    entryPoints: ["web/workers/static-audit-worker.js"],
    outfile: path.join(outdir, "static-audit-worker.js"),
    bundle: true,
    charset: "ascii",
    format: "iife",
    define: { "import.meta.url": "globalThis.__deepbomWorkerModuleUrl" },
    legalComments: "none",
    metafile: true,
    minify: true,
    platform: "browser",
    sourcemap: false,
    target: "es2022",
  });
  if (Object.values(workerResult.metafile.outputs).some((output) => output.imports.length)) {
    throw new Error("The ChatGPT Worker bundle must not depend on external script imports.");
  }
  for (const [name, built] of [["deepbom-widget.js", result], ["static-audit-worker.js", workerResult]]) {
    const output = path.resolve(path.join(outdir, name));
    if (!Object.keys(built.metafile.outputs).map((file) => path.resolve(root, file)).includes(output)) {
      throw new Error(`esbuild did not emit dist/chatgpt/${name}.`);
    }
  }
}

async function bundleLineagePanel() {
  const html=await readFile(path.join(root,'web/search/index.html'),'utf8');
  const start=html.indexOf('<section id="lineage"');
  let depth=0,end=-1;
  for(const match of html.slice(start).matchAll(/<section\b[^>]*>|<\/section>/g)){depth+=match[0].startsWith('</')?-1:1;if(depth===0){end=start+match.index+match[0].length;break;}}
  if(start<0||end<10)throw Error('Lineage panel source missing.');
  const plugin={name:'web-root-imports',setup(b){b.onResolve({filter:/^\/web\//},a=>({path:path.join(root,a.path)}));}};
  for(const [entry,name,define] of [
    ['web/lineage/mcp-panel.js','panel.js',{'__DEEPBOM_LINEAGE_PANEL_HTML__':JSON.stringify(html.slice(start,end))}],
    ['web/search/lineage-worker.js','worker.js',{'import.meta.url':'globalThis.__deepbomWorkerModuleUrl'}],
    ['web/lib/reviewer-worker.js','reviewer-worker.js',{}]
  ]){
    const result=await build({absWorkingDir:root,entryPoints:[entry],outfile:path.join(dist,'mcp-lineage',name),bundle:true,format:'esm',platform:'browser',target:'es2022',minify:true,metafile:true,plugins:[plugin],define,legalComments:'none'});
    if(Object.values(result.metafile.outputs).some(o=>o.imports.length))throw Error('Lineage MCP bundle must contain its script dependencies.');
  }
}

async function bundleClaudeWidget() {
  const outdir = path.join(dist, "claude");
  await mkdir(outdir, { recursive: true });
  const result = await build({
    absWorkingDir: root,
    entryPoints: ["web/claude/deepbom-widget.js"],
    outfile: path.join(outdir, "deepbom-widget.js"),
    bundle: true,
    charset: "ascii",
    format: "esm",
    legalComments: "none",
    metafile: true,
    minify: true,
    platform: "browser",
    sourcemap: false,
    target: "es2022",
    write: true,
  });
  const output = path.resolve(path.join(outdir, "deepbom-widget.js"));
  if (!Object.keys(result.metafile.outputs).map((file) => path.resolve(root, file)).includes(output)) {
    throw new Error("esbuild did not emit dist/claude/deepbom-widget.js.");
  }
}

async function appendServiceWorkerAssets(file, assets) {
  const source = await readFile(file, "utf8");
  const unique = [...new Set(assets)].sort();
  const marker = "const APP_ASSETS = [";
  if (!source.includes(marker)) throw new Error("Service worker APP_ASSETS declaration is missing.");
  const injected = source.replace(marker, `${marker}\n${unique.map((asset) => `  ${JSON.stringify(asset)},`).join("\n")}`);
  await writeFile(file, injected);
}

async function measureFrontendDelivery() {
  const html = await readFile(path.join(dist, "web", "index.html"), "utf8");
  const scriptPaths = [...html.matchAll(/<script\b[^>]*\bsrc="(\.\/[^\"]+)"[^>]*><\/script>/g)]
    .map((match) => match[1]);
  const uniqueScripts = [...new Set(scriptPaths)];
  const gzipBytes = uniqueScripts.reduce((sum, relative) => {
    const bytes = readFileSync(path.join(dist, "web", relative.slice(2)));
    return sum + gzipSync(bytes, { level: 9 }).byteLength;
  }, 0);
  const javascriptRequests = uniqueScripts.length;
  const gzipBudgetBytes = 600 * 1024;
  const requestBudget = 25;
  if (gzipBytes > gzipBudgetBytes) throw new Error(`Pre-interaction JS gzip budget exceeded: ${gzipBytes} > ${gzipBudgetBytes}.`);
  if (javascriptRequests > requestBudget) throw new Error(`Pre-interaction JS request budget exceeded: ${javascriptRequests} > ${requestBudget}.`);
  return {
    schema: "deepbom.frontend_delivery.v1",
    budget_scope: "document scripts before artifact or tool interaction",
    pre_interaction: {
      javascript_requests: javascriptRequests,
      gzip_bytes: gzipBytes,
      javascript_request_budget: requestBudget,
      gzip_byte_budget: gzipBudgetBytes,
      scripts: uniqueScripts,
    },
    application_entry: "web/app.js -> web/app.bundle.js",
    application_load_trigger: "artifact, verified sample, or analysis-tool interaction",
    tflite_wasm_preloaded: false,
  };
}

async function copyDir(source, target) {
  await mkdir(target, { recursive: true });
  const entries = await readdir(source, { withFileTypes: true });
  for (const entry of entries) {
    const sourcePath = path.join(source, entry.name);
    if(['web/admin.html','web/admin.js','web/test.html','web/test.js','web/lib/admin-elements.js','web/lib/admin-usage.js'].includes(path.relative(root,sourcePath).split(path.sep).join('/')))continue;
    const targetPath = path.join(target, entry.name);
    if (entry.isDirectory()) {
      await copyDir(sourcePath, targetPath);
    } else if (entry.isFile()) {
      await copyFile(sourcePath, targetPath);
    }
  }
}

async function copyRuntimeFile(packageName, packageRelative) {
  const source = path.join(root, "node_modules", packageName, packageRelative);
  const fileStat = await stat(source);
  if (!fileStat.isFile()) {
    throw new Error(`Expected runtime file: ${source}`);
  }
  const target = path.join(dist, "vendor", packageName, packageRelative);
  await mkdir(path.dirname(target), { recursive: true });
  await copyFile(source, target);
}

async function copyProjectFile(relativePath) {
  const source = path.join(root, relativePath);
  const target = path.join(dist, relativePath);
  await mkdir(path.dirname(target), { recursive: true });
  await copyFile(source, target);
}

async function rewriteNodeModulesPath(file) {
  const source = await readFile(file, "utf8");
  const rewritten = source
    .replaceAll("../node_modules/h5wasm/", "../vendor/h5wasm/")
    .replaceAll("/node_modules/h5wasm/", "/vendor/h5wasm/")
    .replaceAll("../node_modules/@litertjs/", "../vendor/@litertjs/")
    .replaceAll("/node_modules/@litertjs/", "/vendor/@litertjs/")
    .replaceAll("../node_modules/onnxruntime-web/", "../vendor/onnxruntime-web/")
    .replaceAll("/node_modules/onnxruntime-web/", "/vendor/onnxruntime-web/");
  await writeFile(file, rewritten);
}

async function stripTypeSelfReference(file) {
  const source = await readFile(file, "utf8");
  const rewritten = source.replace(/^\/\* @ts-self-types=.*?\*\/\r?\n/, "");
  await writeFile(file, rewritten);
}

async function minifyProjectAssets(rootDir) {
  const files = await collectFiles(rootDir);
  const javascript = files.filter((file) => path.extname(file).toLowerCase() === ".js"
    && !file.includes(`${path.sep}vendor${path.sep}`)
    && path.basename(file) !== "sw.js");
  const css = files.filter((file) => path.extname(file).toLowerCase() === ".css"
    && !file.includes(`${path.sep}vendor${path.sep}`));
  let sourceBytes = 0;
  let outputBytes = 0;
  for (const file of javascript) {
    const source = await readFile(file, "utf8");
    sourceBytes += Buffer.byteLength(source);
    const result = await transform(source, {
      charset: "ascii",
      format: "esm",
      legalComments: "none",
      loader: "js",
      minify: true,
      minifyIdentifiers: true,
      minifySyntax: true,
      minifyWhitespace: true,
      sourcefile: path.relative(rootDir, file).replaceAll(path.sep, "/"),
      sourcemap: false,
      target: "es2022",
    });
    const output = stripSourceMapReference(result.code);
    outputBytes += Buffer.byteLength(output);
    await writeFile(file, output);
  }
  for (const file of css) {
    const source = await readFile(file, "utf8");
    sourceBytes += Buffer.byteLength(source);
    const result = await transform(source, {
      charset: "ascii",
      legalComments: "none",
      loader: "css",
      minify: true,
      sourcefile: path.relative(rootDir, file).replaceAll(path.sep, "/"),
      sourcemap: false,
      target: "es2022",
    });
    const output = stripSourceMapReference(result.code);
    outputBytes += Buffer.byteLength(output);
    await writeFile(file, output);
  }
  const transformed = new Set([...javascript, ...css]);
  for (const file of files.filter((item) => [".js", ".css"].includes(path.extname(item).toLowerCase()))) {
    if (transformed.has(file)) continue;
    const source = await readFile(file, "utf8");
    const output = stripSourceMapReference(source);
    if (output !== source) await writeFile(file, output);
  }
  return {
    schema: "deepbom.deployment_hardening.v1",
    javascript_files: javascript.length,
    css_files: css.length,
    source_maps: "forbidden",
    javascript_transform: "esbuild minify syntax, whitespace, and identifiers; ESM exports preserved",
    css_transform: "esbuild minify",
    source_bytes: sourceBytes,
    output_bytes: outputBytes,
    byte_reduction_ratio: sourceBytes > 0 ? Number((1 - outputBytes / sourceBytes).toFixed(6)) : 0,
    security_boundary: "Copy-resistance only. Browser-delivered code remains inspectable. TFLite analysis and selected protected projections execute in stripped WASM; ONNX, ExecuTorch, Core ML, GGUF, and SafeTensors analysis uses minified browser modules with isolated Worker execution where payload processing is heavy.",
  };
}

async function collectFiles(rootDir) {
  const files = [];
  for (const entry of await readdir(rootDir, { withFileTypes: true })) {
    const file = path.join(rootDir, entry.name);
    if (entry.isDirectory()) files.push(...await collectFiles(file));
    else if (entry.isFile()) files.push(file);
  }
  return files;
}

async function writeCloudflareStaticAssetHeaders() {
  const commonSecurityHeaders = [
    "  Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' https://storage.googleapis.com https://huggingface.co https://*.huggingface.co https://*.hf.co https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/; worker-src 'self' blob:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'; manifest-src 'self'",
    "  X-Content-Type-Options: nosniff",
    "  X-Frame-Options: DENY",
    "  Cross-Origin-Opener-Policy: same-origin-allow-popups",
    "  Referrer-Policy: strict-origin-when-cross-origin",
    "  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=()",
    "  Strict-Transport-Security: max-age=31536000; includeSubDomains",
  ];
  const publicCrossOriginAssets = [
    "/mcp-lineage/panel.js",
    "/mcp-lineage/worker.js",
    "/mcp-lineage/reviewer-worker.js",
    "/search/search.css",
    "/pkg/gguf_lineage.wasm",
    "/chatgpt/deepbom-widget.js",
    "/chatgpt/static-audit-worker.js",
    "/claude/deepbom-widget.js",
    "/pkg/tflite_wasm_audit_bg.wasm",
  ];
  // Public assets bypass the Worker's UTF-8 response normalization. Preserve
  // the same encoding explicitly at the static asset boundary.
  const utf8ContentTypes = [
    ["/*.js", "text/javascript"],
    ["/*.mjs", "text/javascript"],
    ["/*.css", "text/css"],
    ["/*.json", "application/json"],
    ["/*.webmanifest", "application/manifest+json"],
    ["/*.svg", "image/svg+xml"],
  ];
  const htmlFiles = (await collectFiles(dist))
    .filter((file) => path.extname(file).toLowerCase() === ".html")
    .map((file) => canonicalAssetUrlForHtml(path.relative(dist, file).replaceAll(path.sep, "/")))
    .filter((url) => !url.startsWith("/models/") && (url === "/guides/" || !url.startsWith("/guides/")))
    .sort();
  // One prefix rule covers the generated catalog, independent of model count.
  htmlFiles.push("/models/*", "/guides/*");
  // Source-bound guide JSON and HTML share revalidation; one namespace rule
  // prevents documentation growth from exhausting Cloudflare's 100 rules.
  const rules = [
    "/*",
    ...commonSecurityHeaders,
    "", "/web/sw.js", "  Service-Worker-Allowed: /", "  Cache-Control: no-cache",
    "",
    ...utf8ContentTypes.flatMap(([pattern, contentType]) => [
      pattern,
      `  Content-Type: ${contentType}; charset=utf-8`,
      "",
    ]),
    ...publicCrossOriginAssets.flatMap((asset) => [
      asset,
      "  Access-Control-Allow-Origin: *",
      "  Cross-Origin-Resource-Policy: cross-origin",
      "",
    ]),
    ...htmlFiles.flatMap((asset) => [
      asset,
      "  Cache-Control: private, no-cache, must-revalidate, no-transform",
      "",
    ]),
  ];
  const ruleCount = 2 + utf8ContentTypes.length + publicCrossOriginAssets.length + htmlFiles.length;
  if (ruleCount > 100) {
    throw new Error(`Cloudflare static header rules exceed the 100-rule limit: ${ruleCount}.`);
  }
  await writeFile(path.join(dist, "_headers"), `${rules.join("\n").trimEnd()}\n`);
}

function canonicalAssetUrlForHtml(relativePath) {
  if (relativePath === "index.html") return "/";
  if (relativePath.endsWith("/index.html")) return `/${relativePath.slice(0, -"index.html".length)}`;
  return `/${relativePath.slice(0, -".html".length)}`;
}

function stripSourceMapReference(source) {
  return source
    .replace(/\/\/[#@]\s*sourceMappingURL=.*?(?:\r?\n|$)/g, "")
    .replace(/\/\*[#@]\s*sourceMappingURL=.*?\*\//g, "");
}

async function stampServiceWorkerBuild(file, buildContentSha256) {
  const source = await readFile(file, "utf8");
  const suffix = String(buildContentSha256 || "").slice(0, 16);
  if (!suffix) throw new Error("Build-content SHA-256 is required to stamp the service-worker cache.");
  const rewritten = source.replace(
    /const CACHE_NAME = "([^"]+)";/,
    (_match, cacheName) => `const CACHE_NAME = "${cacheName}-${suffix}";`,
  );
  if (rewritten === source) throw new Error("Could not stamp service-worker CACHE_NAME.");
  await writeFile(file, rewritten);
}

function shellHtml(indexHtml, title) {
  const withAssets = indexHtml.replace(/(src|href)="\.\//g, '$1="/web/');
  return title === undefined ? withAssets : withAssets.replace(/<title>[^<]*<\/title>/, `<title>${title}</title>`);
}

function runtimeFileFromNodeModulesSuffix(suffix) {
  const prefix = "/node_modules/";
  if (!suffix.startsWith(prefix)) {
    throw new Error(`Unsupported runtime cache suffix: ${suffix}`);
  }

  const parts = suffix.slice(prefix.length).split("/");
  const packageName = parts[0].startsWith("@") ? parts.slice(0, 2).join("/") : parts[0];
  const packageRelative = parts.slice(packageName.startsWith("@") ? 2 : 1).join("/");

  if (!packageName || !packageRelative) {
    throw new Error(`Invalid runtime cache suffix: ${suffix}`);
  }

  return { packageName, packageRelative };
}

// Large Extended BOMs stay in the public repository; the site ships the small download index.
await mkdir(path.join(dist,'evidence/models/variants'),{recursive:true});
await copyFile(path.join(root,'evidence/models/variants/2026-12-08-full-analysis/catalog.json'),path.join(dist,'evidence/models/variants/catalog.json'));
