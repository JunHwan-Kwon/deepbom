import {checkBomDistribution} from './check-bom-distribution.mjs';
import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { pathToFileURL } from "node:url";
import {
  parseAppAssets,
  parseRuntimeCacheableSuffixes,
} from "./sw-utils.mjs";
import { privateModuleDistLeakNeedles } from "./private-wasm-modules.mjs";
import { inspectWasmFile } from "./wasm-binary-hardening.mjs";
import { PUBLIC_SAMPLE_MODELS } from "../web/lib/sample-models.js";
import { AGENT_PLUGIN_VERSION } from "../bin/deepbom-public-contract-versions.mjs";

const distRoot = "dist";
// Check the deployed shell, not just the source: production rewriting once
// replaced the current comparison title with a retired format-specific title.
const homeSource = readFileSync("web/index.html", "utf8");
const homeBuilt = readFileSync(path.join(distRoot, "index.html"), "utf8");
const sourceTitle = homeSource.match(/<title>([^<]+)<\/title>/)?.[1];
if (!sourceTitle || homeBuilt.match(/<title>([^<]+)<\/title>/)?.[1] !== sourceTitle) {
  throw new Error("Built home title differs from the canonical source title.");
}
for (const selector of ['property="og:title"', 'name="twitter:title"']) {
  if (!homeBuilt.includes(`${selector} content="${sourceTitle}"`)) {
    throw new Error(`Built home ${selector} differs from the canonical source title.`);
  }
}
const sourceDescription = homeSource.match(/name="description" content="([^"]+)"/)?.[1];
for (const selector of ['name="description"', 'property="og:description"', 'name="twitter:description"']) {
  if (!sourceDescription || !homeBuilt.includes(`${selector} content="${sourceDescription}"`)) {
    throw new Error(`Built home ${selector} differs from the canonical source description.`);
  }
}
const builtSitemap = readFileSync(path.join(distRoot, "sitemap.xml"), "utf8");
if (/<loc>https:\/\/deepbom\.org\/verify\/?<\/loc>/.test(builtSitemap)) {
  throw new Error("The noindex report verifier must not be listed in the built sitemap.");
}
const packageDocument = JSON.parse(readFileSync("package.json", "utf8"));
const distSwPath = path.join(distRoot, "web", "sw.js");
const distBuildMetadataPath = path.join(distRoot, "web", "lib", "build-metadata.js");
if (!existsSync(distBuildMetadataPath)) {
  throw new Error("dist/web/lib/build-metadata.js is missing. Run `npm run build:worker` before checking dist assets.");
}
const { ANALYZER_BUNDLE_CONTENT_SHA256 } = await import(`${pathToFileURL(path.resolve(distBuildMetadataPath)).href}?dist-asset-check=${Date.now()}`);
const blockedDistExtensions = new Set([
  ".ckpt",
  ".gguf",
  ".h5",
  ".keras",
  ".mlmodel",
  ".npy",
  ".npz",
  ".onnx",
  ".pb",
  ".pt",
  ".pth",
  ".safetensors",
  ".tflite",
]);
const privateDistLeakNeedles = privateModuleDistLeakNeedles();
const publicAnalyzerWasm = path.join(distRoot, "pkg", "tflite_wasm_audit_bg.wasm");
const protectedDeepBomRoot = path.join(distRoot, "web", "protected", "deepbom", "pkg");
const protectedDeepBomWasm = path.join(protectedDeepBomRoot, "deepbom_wasm_bg.wasm");
const protectedDeepBomJs = path.join(protectedDeepBomRoot, "deepbom_wasm.js");
const protectedDeepBomSourceTypes = path.join("web", "protected", "deepbom", "pkg", "deepbom_wasm.d.ts");
const protectedDeploymentMetadata = [
  path.join(protectedDeepBomRoot, "deepbom_wasm.d.ts"),
  path.join(protectedDeepBomRoot, "deepbom_wasm_bg.wasm.d.ts"),
  path.join(protectedDeepBomRoot, "package.json"),
];
const deploymentExcludedFloatSample = path.join(distRoot, "web", "samples", "mobilenet_v1_025_224_float.tflite");
const deploymentExcludedSyntheticOnnx = path.join(distRoot, "web", "samples", "sample_cnn_float.onnx");
const deploymentHardeningManifest = path.join(distRoot, "deployment-hardening.json");
const frontendDeliveryManifest = path.join(distRoot, "frontend-delivery.json");
const cloudflareStaticHeadersPath = path.join(distRoot, "_headers");
const chatGptDeploymentFiles = [
  path.join(distRoot, "chatgpt", "index.html"),
  path.join(distRoot, "chatgpt", "deepbom-widget.js"),
  path.join(distRoot, "chatgpt", "static-audit-worker.js"),
  path.join(distRoot, "chatgpt", "deepbom-app-icon.svg"),
  path.join(distRoot, "server.json"),
];
const portablePluginDeploymentFiles = [
  path.join(distRoot, "plugin.json"),
  path.join(distRoot, "mcp.json"),
];
const publicSampleModelPaths = new Set(PUBLIC_SAMPLE_MODELS
  .map((sample) => sample.path)
  .filter((samplePath) => samplePath.startsWith("samples/"))
  .map((samplePath) => `dist/web/${samplePath}`));
const publicAnalyzerNeedles = [
  "deepbom.deployment_frontier.v1.6",
  "deepbom.deployment_delta.v1.1",
  "deepbom.delegation_repair.v1.3",
  "se_global_pool_keepdims",
  "2026-07-29.1",
  "2026-08-13.1",
  "deepbom.channel_vitality.v1",
  "deepbom.rounding_equivalence.v1",
  "deepbom.numerical_abi_propagation.v1.1",
  "2026-07-28.1",
  "exact_zero_kernel_slice_count",
  "min_threshold_eligible_grid_utilization",
  "bias_int32_utilization_sample",
];
const protectedSelectorNeedles = [
  "deepbom.xnnpack_selector_evidence.v2",
  "SOURCE_ENUMERATED_CANDIDATE_SET",
  "L6088-L6112",
  "545f0fd6bab43186819199cf846a1f1cbb5eaa2b1df9b70e5e43431185f2b7f6",
  "F32 GEMM WASM relaxed SIMD",
  "deepbom.ort_source_compatibility.v1.15",
  "deepbom.ort_ep_portability_frontier.v2",
  "SOURCE_ARTIFACT_CONDITION_DEFINITE_FAIL",
  "23ecda7c40bacc71f5362ec01f994f50eab809324587d3e8a2cac46ff707652c",
  "d1c94c1b4b890350a5ff8cc8bf24bd062b09b7a0689293afb1fdc1f7e987b479",
  "fa3d663df091a0cadc85d902a12d84d7465bfec8cf7433861f82b99f921278a4",
  "a00b931b8df0db12e03c3346ef9d1abc84200156e1910acaa40dd622711978c9",
  "b79ae7035295a6009879b4d8f882ff4a9402726e53533b9d3787fe50e0a42664",
  "ort_dependency_manifest",
];
const protectedImplementationLeakNeedles = [
  "L6088-L6112",
  "F32 GEMM WASM relaxed SIMD",
  "const RELEASES = Object.freeze",
  "NEW_RELEASE_FLOOR_SOURCES",
  "ASSIGNMENT_CAPTURE_SOURCES",
  "SCHEMA_SOURCES = Object.freeze(new Map",
  '["0.1", 8, 1, 3]',
  "ort_dependency_manifest",
];

if (!existsSync(distSwPath)) {
  throw new Error("dist/web/sw.js is missing. Run `npm run build:worker` before checking dist assets.");
}

if (!existsSync(cloudflareStaticHeadersPath)) {
  throw new Error("dist/_headers is missing; asset-first delivery would drop browser security and MCP runtime CORS headers.");
}
const cloudflareStaticHeaders = readFileSync(cloudflareStaticHeadersPath, "utf8");
for (const requiredHeaderContract of [
  "/*",
  "Content-Security-Policy: default-src 'self'",
  "X-Content-Type-Options: nosniff",
  "X-Frame-Options: DENY",
  "Strict-Transport-Security: max-age=31536000; includeSubDomains",
  "/chatgpt/deepbom-widget.js",
  "/chatgpt/static-audit-worker.js",
  "/claude/deepbom-widget.js",
  "/mcp-lineage/reviewer-worker.js",
  "/pkg/tflite_wasm_audit_bg.wasm",
  "Access-Control-Allow-Origin: *",
  "Cross-Origin-Resource-Policy: cross-origin",
  "Cache-Control: private, no-cache, must-revalidate, no-transform",
]) {
  if (!cloudflareStaticHeaders.includes(requiredHeaderContract)) {
    throw new Error(`dist/_headers is missing the static delivery contract: ${requiredHeaderContract}`);
  }
}

const distSwSource = readFileSync(distSwPath, "utf8");
const expectedBuildCacheSuffix = ANALYZER_BUNDLE_CONTENT_SHA256.slice(0, 16);
if (!expectedBuildCacheSuffix || !new RegExp(`const CACHE_NAME = "[^"]+-${expectedBuildCacheSuffix}";`).test(distSwSource)) {
  throw new Error("dist service-worker cache name is not bound to the analyzer build-content SHA-256.");
}
const appAssets = parseAppAssets(distSwSource);
const runtimeSuffixes = parseRuntimeCacheableSuffixes(distSwSource);

const expected = [
  ...appAssets.map((asset) => [asset, distPathForAppAsset(asset)]),
  ...runtimeSuffixes.map((suffix) => [suffix, distPathForAbsoluteSuffix(suffix)]),
].filter(([, filePath]) => filePath);

const missing = expected.filter(([, filePath]) => !existsSync(filePath));
if (missing.length) {
  throw new Error(`dist is missing service-worker cacheable assets: ${missing.map(([asset]) => asset).join(", ")}`);
}

const unresolvedNodeModules = [
  path.join(distRoot, "web", "app.js"),
  path.join(distRoot, "web", "onnx.js"),
  path.join(distRoot, "web", "sw.js"),
  path.join(distRoot, "web", "lib", "runtime-module-loader.js"),
].filter((filePath) => existsSync(filePath) && readFileSync(filePath, "utf8").includes("node_modules"));

if (unresolvedNodeModules.length) {
  throw new Error(`dist still references node_modules paths: ${unresolvedNodeModules.join(", ")}`);
}

if (existsSync(deploymentExcludedFloatSample)) {
  throw new Error("dist must exclude the internal FLOAT32 MobileNet fixture.");
}
if (existsSync(deploymentExcludedSyntheticOnnx)) throw new Error("dist must exclude the synthetic ONNX regression fixture.");
for (const relative of ["receipts/index.html", "receipts/spec/index.html", "lineage/index.html", "web/lineage/mcp-panel.js", "web/lineage/resource.js"]) {
  if (!existsSync(path.join(distRoot, relative))) throw new Error(`Missing reviewer or legacy MCP route asset: ${relative}`);
}
if (existsSync(path.join(distRoot, "lineage/mcp-panel.js"))) {
  throw new Error("The history route must not relocate legacy MCP modules and break their relative imports.");
}
const missingChatGptDeploymentFiles = chatGptDeploymentFiles.filter((filePath) => !existsSync(filePath));
if (missingChatGptDeploymentFiles.length) {
  throw new Error(`dist is missing ChatGPT discovery/runtime assets: ${missingChatGptDeploymentFiles.join(", ")}`);
}
const missingPortablePluginDeploymentFiles = portablePluginDeploymentFiles.filter((filePath) => !existsSync(filePath));
if (missingPortablePluginDeploymentFiles.length) {
  throw new Error(`dist is missing portable Agent Plugin manifests: ${missingPortablePluginDeploymentFiles.join(", ")}`);
}
const deployedPluginManifest = JSON.parse(readFileSync(path.join(distRoot, "plugin.json"), "utf8"));
const deployedMcpManifest = JSON.parse(readFileSync(path.join(distRoot, "mcp.json"), "utf8"));
if (deployedPluginManifest.name !== "deepbom"
  || deployedPluginManifest.version !== AGENT_PLUGIN_VERSION
  || deployedMcpManifest.mcpServers?.["deepbom-artifact-evidence"]?.url !== "https://deepbom.org/mcp") {
  throw new Error("dist portable Agent Plugin manifests must identify the stable Agent contract and public MCP endpoint.");
}
const deployedChatGptPage = readFileSync(path.join(distRoot, "chatgpt", "index.html"), "utf8");
if (!deployedChatGptPage.includes('rel="canonical" href="https://deepbom.org/chatgpt/"')
  || !deployedChatGptPage.includes("https://deepbom.org/mcp")) {
  throw new Error("dist ChatGPT guide must preserve its canonical URL and MCP endpoint.");
}
const deployedServerMetadata = JSON.parse(readFileSync(path.join(distRoot, "server.json"), "utf8"));
if (deployedServerMetadata.version !== packageDocument.version
  || !deployedServerMetadata.remotes?.some((remote) => remote.url === "https://deepbom.org/mcp")) {
  throw new Error("dist server.json must identify the current release and public MCP endpoint.");
}
checkDeploymentHardening();
checkFrontendDelivery();
for (const brief of ["regulatory", "quality", "engineering"]) {
  if (!existsSync(path.join(distRoot, "evaluate", brief, "index.html"))) {
    throw new Error(`dist evaluation route is missing: /evaluate/${brief}/`);
  }
}

const medicalShell = readFileSync(path.join(distRoot, "medical.html"), "utf8");
const homeShell = readFileSync(path.join(distRoot, "index.html"), "utf8");
for (const [name, html] of [["home", homeShell], ["medical", medicalShell]]) {
  if (/<base\b/i.test(html) || !html.includes('/web/bootstrap.js')) {
    throw new Error(`${name} must use absolute assets and same-document hash links without a base URL.`);
  }
}
if (!medicalShell.includes('Medical model evidence workspace') || !medicalShell.includes('/evaluate/regulatory/')) {
  throw new Error("The medical workspace must explain its scope and link to public review guidance.");
}
if (medicalShell.includes("Regulatory Bundle ZIP")) {
  throw new Error("The medical shell must retain shared runtime injection without duplicating regulatory controls.");
}

// Exact reviewed demo bytes may be served in the Skill and validation kit.
const fixturePins = JSON.parse(readFileSync("config/public-synthetic-fixtures.v1.json", "utf8")).files;
const publishedFixturePins = new Map(["fp32", "int8"].map(name => {
  const source = `skills/deepbom-model-evidence/examples/${name}.onnx`;
  const pin = fixturePins.find(row => row.path === source);
  if (!pin) throw new Error(`Missing reviewed Skill demo pin: ${source}`);
  const kitSource = `web/evaluate/quality/validation-kit/${name}.onnx`;
  const kitPin = fixturePins.find(row => row.path === kitSource);
  if (!kitPin || kitPin.sha256 !== pin.sha256 || kitPin.byte_length !== pin.byte_length) throw new Error(`Validation kit fixture differs from reviewed demo: ${name}`);
  return [[`dist/${source}`, pin], [`dist/evaluate/quality/validation-kit/${name}.onnx`, kitPin]];
}).flat());
for (const pin of fixturePins.filter(row => row.path.startsWith("web/evaluate/quality/validation-kit/") || row.path === "web/lineage/example/fine-tuned-int8.onnx")) {
  publishedFixturePins.set(`dist/${pin.path.slice(4)}`, pin);
}
const comparisonExamples = JSON.parse(readFileSync("web/samples/model-changes/manifest.json", "utf8"));
for (const [name, pin] of Object.entries(comparisonExamples.files)) {
  if (path.basename(name) !== name || !/^[a-f0-9]{64}$/.test(pin.sha256) || !Number.isSafeInteger(pin.bytes) || pin.bytes <= 0) {
    throw new Error(`Invalid reviewed comparison fixture pin: ${name}`);
  }
  publishedFixturePins.set(`dist/web/samples/model-changes/${name}`, {sha256:pin.sha256, byte_length:pin.bytes});
}
const blockedDistPaths = collectDistPaths(distRoot).filter(isBlockedDistPath);
if (blockedDistPaths.length) {
  throw new Error(`dist contains private/generated local artifacts:\n${blockedDistPaths.map((file) => `  - ${file}`).join("\n")}`);
}

const reportPage = path.join(distRoot, "reports", "optimization", "index.html");
if (!existsSync(reportPage)
  || !readFileSync(reportPage, "utf8").includes('/web/lib/optimization-report-page.js')) {
  throw new Error("dist is missing the public optimization report viewer.");
}
const evidenceReportPage = path.join(distRoot, "reports", "evidence", "index.html");
if (!existsSync(evidenceReportPage)
  || !readFileSync(evidenceReportPage, "utf8").includes('/web/lib/evidence-workflow-page.js')) {
  throw new Error("dist is missing the public evidence review viewer.");
}

checkProtectedSelectorBoundary();

checkBomDistribution();
console.log(`Dist service-worker asset check passed (${expected.length} cacheable assets, ${blockedDistPaths.length} private artifacts).`);

function checkProtectedSelectorBoundary() {
  for (const filePath of [publicAnalyzerWasm, protectedDeepBomWasm, protectedDeepBomJs, protectedDeepBomSourceTypes]) {
    if (!existsSync(filePath)) throw new Error(`Selector protection check is missing build artifact: ${filePath}`);
  }
  for (const filePath of [publicAnalyzerWasm, protectedDeepBomWasm]) {
    const inspection = inspectWasmFile(filePath);
    if (inspection.customSections.length || inspection.sensitivePaths.length) {
      throw new Error(`Deploy WASM is not hardened: ${filePath}; custom=${inspection.customSections.join(",") || "none"}; internal_paths=${inspection.sensitivePaths.length}.`);
    }
  }
  const leakedMetadata = protectedDeploymentMetadata.filter((filePath) => existsSync(filePath));
  if (leakedMetadata.length) throw new Error(`Protected runtime dist includes non-runtime package metadata: ${leakedMetadata.join(", ")}`);
  if (readFileSync(protectedDeepBomJs, "utf8").includes("@ts-self-types")) {
    throw new Error("Protected runtime JS still advertises a deployment-excluded TypeScript contract.");
  }
  const publicBytes = readFileSync(publicAnalyzerWasm).toString("utf8");
  const protectedBytes = readFileSync(protectedDeepBomWasm).toString("utf8");
  const missingPublic = publicAnalyzerNeedles.filter((needle) => !publicBytes.includes(needle));
  if (missingPublic.length) {
    throw new Error(`Public analyzer WASM is missing public analysis evidence: ${missingPublic.join(", ")}`);
  }
  const leaked = protectedSelectorNeedles.filter((needle) => publicBytes.includes(needle));
  if (leaked.length) {
    throw new Error(`Public analyzer WASM contains protected selector evidence: ${leaked.join(", ")}`);
  }
  const missingProtected = protectedSelectorNeedles.filter((needle) => !protectedBytes.includes(needle));
  if (missingProtected.length) {
    throw new Error(`Protected DEEPBOM WASM is missing selector evidence: ${missingProtected.join(", ")}`);
  }
  const publicDistFiles = collectDistPaths(distRoot)
    .filter((filePath) => !filePath.startsWith(`${protectedDeepBomRoot}${path.sep}`));
  const implementationLeaks = [];
  for (const filePath of publicDistFiles) {
    const bytes = readFileSync(filePath).toString("utf8");
    for (const needle of protectedImplementationLeakNeedles) {
      if (bytes.includes(needle)) implementationLeaks.push(`${needle} in ${filePath}`);
    }
  }
  if (implementationLeaks.length) {
    throw new Error(`Public dist contains protected rulepack implementation fingerprints: ${implementationLeaks.join(", ")}`);
  }
  const typeDefs = readFileSync(protectedDeepBomSourceTypes, "utf8");
  if (!typeDefs.includes("analyze_deepbom")
    || typeDefs.includes("analyze_xnnpack_selector")
    || typeDefs.includes("analyze_ort_compatibility")) {
    throw new Error("Protected DEEPBOM TypeScript definitions must expose only the aggregate business analysis API.");
  }
}

function checkDeploymentHardening() {
  if (!existsSync(deploymentHardeningManifest)) {
    throw new Error("dist/deployment-hardening.json is missing.");
  }
  const manifest = JSON.parse(readFileSync(deploymentHardeningManifest, "utf8"));
  if (manifest.schema !== "deepbom.deployment_hardening.v1"
    || manifest.source_maps !== "forbidden"
    || !(manifest.javascript_files > 0)
    || !(manifest.css_files > 0)
    || !(manifest.output_bytes < manifest.source_bytes)) {
    throw new Error(`Deployment hardening manifest is incomplete: ${JSON.stringify(manifest)}`);
  }
  const deployedFiles = collectDistPaths(distRoot);
  const sourceMaps = deployedFiles.filter((filePath) => filePath.toLowerCase().endsWith(".map"));
  if (sourceMaps.length) {
    throw new Error(`dist contains forbidden source maps: ${sourceMaps.join(", ")}`);
  }
  const mapReferences = deployedFiles
    .filter((filePath) => [".js", ".css", ".html"].includes(path.extname(filePath).toLowerCase()))
    .filter((filePath) => /sourceMappingURL\s*=/.test(readFileSync(filePath, "utf8")));
  if (mapReferences.length) {
    throw new Error(`dist contains forbidden source-map references: ${mapReferences.join(", ")}`);
  }
  const sourceApp = readFileSync(path.join("web", "app.js"), "utf8");
  const deployedApp = readFileSync(path.join(distRoot, "web", "app.js"), "utf8");
  if (!(deployedApp.length < sourceApp.length * 0.8)) {
    throw new Error(`dist/web/app.js was not materially minified (${deployedApp.length}/${sourceApp.length} bytes).`);
  }
}

function checkFrontendDelivery() {
  // Validate public URLs, not source-tree paths: guide assets move during build.
  for (const page of ["index.html", "get-started/index.html", "chatgpt/index.html", "claude/index.html"]) {
    const html = readFileSync(path.join(distRoot, page), "utf8");
    const base = new URL(/<base\b[^>]*href=["']([^"']+)["']/i.exec(html)?.[1] || "./", "https://deepbom.org/" + page);
    for (const [tag] of html.matchAll(/<(?:script|link)\b[^>]*>/gi)) {
      const attrs = Object.fromEntries([...tag.matchAll(/([\w-]+)=["']([^"']*)["']/g)].map(([, key, value]) => [key.toLowerCase(), value]));
      const asset = /^<script/i.test(tag) ? attrs.src : attrs.rel === "stylesheet" ? attrs.href : null;
      if (!asset) continue;
      const url = new URL(asset, base);
      if (url.origin === "https://deepbom.org" && !existsSync(path.join(distRoot, decodeURIComponent(url.pathname)))) {
        throw new Error(`${page} references a missing deployed script or stylesheet: ${asset}`);
      }
    }
  }
  if (!existsSync(frontendDeliveryManifest)) throw new Error("dist/frontend-delivery.json is missing.");
  const manifest = JSON.parse(readFileSync(frontendDeliveryManifest, "utf8"));
  if (manifest.schema !== "deepbom.frontend_delivery.v1"
    || manifest.pre_interaction?.javascript_requests > manifest.pre_interaction?.javascript_request_budget
    || manifest.pre_interaction?.gzip_bytes > manifest.pre_interaction?.gzip_byte_budget
    || manifest.tflite_wasm_preloaded !== false) {
    throw new Error(`Frontend delivery manifest is invalid: ${JSON.stringify(manifest)}`);
  }
  const appShim = readFileSync(path.join(distRoot, "web", "app.js"), "utf8");
  if (!/export\s*\*\s*from\s*["']\.\/app\.bundle\.js["']/.test(appShim)) {
    throw new Error("dist/web/app.js must preserve the bundled application exports for lazy browser tools.");
  }
  if (!existsSync(path.join(distRoot, "web", "app.bundle.js"))) {
    throw new Error("dist/web/app.bundle.js is missing.");
  }
  const shellAssets = /const APP_SHELL_ASSETS = \[([\s\S]*?)\];/.exec(distSwSource)?.[1] || "";
  if (/tflite_wasm_audit|app\.bundle|\.\/app\.js/.test(shellAssets)) {
    throw new Error("Service-worker installation must not preload the analyzer or application bundle.");
  }
}

function distPathForAppAsset(asset) {
  if (asset === "./") return path.join(distRoot, "web", "index.html");
  if (asset.startsWith("./")) return path.join(distRoot, "web", asset.slice(2));
  if (asset.startsWith("../")) return path.join(distRoot, asset.slice(3));
  return "";
}

function distPathForAbsoluteSuffix(suffix) {
  if (!suffix.startsWith("/")) return "";
  return path.join(distRoot, suffix.slice(1));
}

function collectDistPaths(root) {
  const paths = [];
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    const filePath = path.join(root, entry.name);
    if (entry.isDirectory()) {
      paths.push(...collectDistPaths(filePath));
    } else if (entry.isFile()) {
      paths.push(filePath);
    }
  }
  return paths;
}

function isBlockedDistPath(filePath) {
  const normalized = filePath.replaceAll(path.sep, "/");
  if (normalized.toLowerCase().endsWith(".map")) return true;
  const pin = publishedFixturePins.get(normalized);
  if (pin) {
    const bytes = readFileSync(filePath);
    return bytes.length !== pin.byte_length || createHash("sha256").update(bytes).digest("hex") !== pin.sha256;
  }
  // Only the exact authored 444-byte ONNX fixture may be served from these guides.
  // Do not exempt an entire documentation directory or arbitrary model files.
  if (["dist/guides/evidence-ir/standards/examples/observable.onnx", "dist/guides/reference/aibom-authoring/example/observable.onnx"].includes(normalized)) {
    const bytes = readFileSync(filePath);
    return bytes.length !== 444 || createHash("sha256").update(bytes).digest("hex") !== "8ce06154387986eca0983e7d9fa69501b7cc5b8bfa72c4ee33e33038a2994140";
  }
  if (normalized.startsWith("dist/web/samples/") && blockedDistExtensions.has(path.extname(normalized).toLowerCase())) {
    return !publicSampleModelPaths.has(normalized);
  }
  return privateDistLeakNeedles.some((needle) => normalized.includes(needle))
    || (normalized.includes("/reports/") && !["dist/reports/optimization/index.html", "dist/reports/evidence/index.html"].includes(normalized))
    || normalized.includes("/docs/private/")
    || normalized.endsWith(".local.md")
    || normalized.includes("LOCAL_PRIVATE_ROADMAP")
    || blockedDistExtensions.has(path.extname(normalized).toLowerCase());
}

// Public HTML must share a card; internal UI is Worker-authenticated, never a CDN asset.
for(const file of ['web/admin.html','web/admin.js','web/test.html','web/test.js','web/lib/admin-elements.js','web/lib/admin-usage.js','admin.html','test.html'])if(existsSync(path.join(distRoot,file)))throw Error('Private UI leaked into static assets: '+file);
if(/id="(?:adminOpen|adminPanel)"|Admin Console/.test(homeBuilt))throw Error('Public home contains administrator UI.');
let socialPages=0;
for(const file of collectDistPaths(distRoot).filter(f=>f.endsWith('.html'))){
 const html=readFileSync(file,'utf8');if(!/<head[\s>]/i.test(html))continue;
 if(!/<meta[^>]+property="og:image"[^>]+content="https:\/\/deepbom\.org\//.test(html)||!/<meta[^>]+name="twitter:card"[^>]+content="summary_large_image"/.test(html))throw Error('Missing public share metadata: '+file);
 socialPages++;
}
console.log(`Share cards checked on ${socialPages} HTML documents; private UI excluded.`);
