import { assertSpdx30 } from "./spdx-30-schema.mjs";
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import { CONVERSATION_LANGUAGE_GUIDANCE } from "../web/lib/conversation-language.js";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { chromium } from "playwright";
import { launchChromium } from "./browser-launch.mjs";
import AdmZip from "adm-zip";
import { assertCycloneDx17 } from "./cyclonedx-17-schema.mjs";
import { assertSpdx23 } from "./spdx-23-schema.mjs";
import Ajv from "ajv";
import { CHATGPT_MCP_CONTRACT, routeChatGptMcp } from "../worker/chatgpt-mcp.js";

const historicalTools = JSON.parse(await readFile("scripts/fixtures/chatgpt-tools-20260916.json", "utf8")).tools;
const schemaValidator = new Ajv({ strict: false, allowUnionTypes: true });
let hostDefinition = "historical";
async function installToolBridge(page) {
  await page.exposeFunction("__deepbomTestToolCall", async (name, args) => {
    let tool = (hostDefinition === "current" ? CHATGPT_MCP_CONTRACT.tools : historicalTools).find(row => row.name === name);
    if (!tool) throw new Error("This host has not enabled the requested tool definition yet.");
    if (hostDefinition === "v2" && name === "deepbom_publish_analysis") {
      const schema = CHATGPT_MCP_CONTRACT.tools.find(row => row.name === name).outputSchema.anyOf[1];
      tool = { inputSchema: { type: "object", properties: { result: schema }, required: ["result"], additionalProperties: false }, outputSchema: schema };
    }
    const input = schemaValidator.compile(tool.inputSchema);
    if (!input(args)) throw new Error("Input schema validation failed: " + JSON.stringify(input.errors));
    const request = new Request(process.env.DEEPBOM_WIDGET_MCP_ENDPOINT || "https://deepbom.org/mcp", {
      method: "POST", headers: { "content-type": "application/json", accept: "application/json, text/event-stream" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } }),
    });
    const response = await (process.env.DEEPBOM_WIDGET_MCP_ENDPOINT ? fetch(request) : routeChatGptMcp(request));
    assert.equal(response.status, 200);
    const body = await response.json();
    if (body.error) throw new Error(body.error.message);
    const output = schemaValidator.compile(tool.outputSchema);
    assert(output(body.result.structuredContent), JSON.stringify(output.errors));
    return body.result;
  });
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const artifactPath = path.join(root, "web", "samples", "sample_cnn_float.onnx");
const artifact = await readFile(artifactPath);
const expectedSha256 = createHash("sha256").update(artifact).digest("hex");
const tfliteArtifactPath = path.join(root, "web", "samples", "mobilenet_v2_1.0_224_quant.tflite");
const tfliteArtifact = await readFile(tfliteArtifactPath);
const expectedTfliteSha256 = createHash("sha256").update(tfliteArtifact).digest("hex");
const temporary = await mkdtemp(path.join(tmpdir(), "deepbom-chatgpt-widget-"));
const bundlePath = path.join(temporary, "deepbom-widget.js");
const workerBundlePath = path.join(temporary, "static-audit-worker.js");

await build({
  absWorkingDir: root,
  entryPoints: ["web/chatgpt/deepbom-widget.js"],
  outfile: bundlePath,
  bundle: true,
  charset: "ascii",
  format: "esm",
  legalComments: "none",
  minify: true,
  platform: "browser",
  sourcemap: false,
  target: "es2022",
});
await build({
  absWorkingDir: root,
  entryPoints: ["web/workers/static-audit-worker.js"],
  outfile: workerBundlePath,
  bundle: true,
  charset: "ascii",
  format: "iife",
  define: { "import.meta.url": "globalThis.__deepbomWorkerModuleUrl" },
  legalComments: "none",
  minify: true,
  platform: "browser",
  sourcemap: false,
  target: "es2022",
});
const [bundle, workerBundle, tfliteWasm] = await Promise.all([
  readFile(process.env.DEEPBOM_WIDGET_DIST ? path.join(process.env.DEEPBOM_WIDGET_DIST, "chatgpt/deepbom-widget.js") : bundlePath),
  readFile(process.env.DEEPBOM_WIDGET_DIST ? path.join(process.env.DEEPBOM_WIDGET_DIST, "chatgpt/static-audit-worker.js") : workerBundlePath),
  readFile(path.join(process.env.DEEPBOM_WIDGET_DIST || root, "pkg", "tflite_wasm_audit_bg.wasm")),
]);
// Isolated interaction harness: the real engine/bridge is tested below; this
// bundle lets us deterministically inject query failures and late completions.
const navigationBundle = (await build({ absWorkingDir: root, entryPoints: ["web/lib/evidence-query-view.js"], bundle: true, format: "esm", platform: "browser", target: "es2022", write: false })).outputFiles[0].contents;
const requests = [];
const assetRequests = [];
let assetOrigin;
const server = createServer((request, response) => {
  const url = new URL(request.url || "/", "http://127.0.0.1");
  assetRequests.push({ path: url.pathname, method: request.method });
  response.setHeader("access-control-allow-origin", "*");
  response.setHeader("cross-origin-resource-policy", "cross-origin");
  if (["/host.html", "/sandbox.html", "/host-no-download.html", "/sandbox-no-download.html"].includes(url.pathname)) {
    response.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    const noDownloads = url.pathname.includes("no-download");
    const child = url.pathname.startsWith("/host") ? (noDownloads ? "/sandbox-no-download.html" : "/sandbox.html") : "/test.html";
    response.end(`<!doctype html><iframe name="${child === "/test.html" ? "widget" : "sandbox"}" sandbox="allow-scripts allow-same-origin${noDownloads ? "" : " allow-downloads"}" src="${child}" style="width:900px;height:900px"></iframe>`);
    return;
  }
  if (url.pathname === "/query-navigation.html") {
    response.writeHead(200, { "content-type": "text/html" }); response.end('<!doctype html><main id="host"></main>'); return;
  }
  if (url.pathname === "/query-navigation.js") {
    response.writeHead(200, { "content-type": "text/javascript" }); response.end(navigationBundle); return;
  }
  if (url.pathname === "/test.html") {
    response.setHeader("content-security-policy", `default-src 'none'; script-src ${assetOrigin} 'wasm-unsafe-eval'; worker-src blob:; connect-src ${assetOrigin} https://chatgpt-files.example; style-src 'unsafe-inline'; img-src data: blob:`);
    response.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
    response.end(`<!doctype html><html><body><main id="deepbom-chatgpt-root"></main><script type="module" src="${assetOrigin}/chatgpt/deepbom-widget.js?v=cross-origin-test"></script></body></html>`);
    return;
  }
  if (url.pathname === "/chatgpt/deepbom-widget.js") {
    response.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" });
    response.end(bundle);
    return;
  }
  if (url.pathname === "/chatgpt/static-audit-worker.js") {
    response.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" });
    response.end(workerBundle);
    return;
  }
  if (url.pathname === "/pkg/tflite_wasm_audit_bg.wasm") {
    response.writeHead(200, { "content-type": "application/wasm", "content-length": tfliteWasm.byteLength, "cache-control": "no-store" });
    response.end(tfliteWasm);
    return;
  }
  if (url.pathname === "/artifact.onnx") {
    requests.push({ method: request.method, range: request.headers.range || null });
    // Exercise the widget's CORS/attachment fallback: not every attachment
    // origin exposes HEAD, while byte-range GET remains available.
    if (request.method === "HEAD") {
      response.writeHead(405, { allow: "GET" });
      response.end();
      return;
    }
    const match = String(request.headers.range || "").match(/^bytes=(\d+)-(\d+)$/);
    if (match) {
      const start = Number(match[1]);
      const end = Math.min(Number(match[2]), artifact.byteLength - 1);
      const body = artifact.subarray(start, end + 1);
      response.writeHead(206, {
        "content-type": "application/octet-stream",
        "content-length": body.byteLength,
        "content-range": `bytes ${start}-${end}/${artifact.byteLength}`,
        "accept-ranges": "bytes",
        "cache-control": "no-store",
      });
      response.end(body);
      return;
    }
    response.writeHead(200, {
      "content-type": "application/octet-stream",
      "content-length": artifact.byteLength,
      "cache-control": "no-store",
    });
    response.end(artifact);
    return;
  }
  response.writeHead(404).end();
});

let browser;
try {
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  assert(address && typeof address === "object");
  const origin = `http://localhost:${address.port}`;
  assetOrigin = process.env.DEEPBOM_WIDGET_ASSET_ORIGIN || `http://127.0.0.1:${address.port}`;
  assert.notEqual(origin, assetOrigin, "The host document and deployed assets must have different origins");
  const fileUrl = "https://chatgpt-files.example/artifact.onnx";
  browser = await launchChromium(chromium);
  const page = await browser.newPage();
  await installToolBridge(page);
  const browserErrors = [];
  page.on("pageerror", (error) => browserErrors.push(`pageerror: ${error.message}`));
  page.on("console", (message) => {
    if (message.type() === "error") browserErrors.push(`console: ${message.text()}`);
  });
  await page.route(fileUrl, async (route, request) => {
    const range = request.headers().range || null;
    requests.push({ method: request.method(), range });
    if (request.method() === "HEAD") {
      await route.fulfill({ status: 405, headers: { allow: "GET" }, body: "" });
      return;
    }
    const match = String(range || "").match(/^bytes=(\d+)-(\d+)$/);
    if (match) {
      const start = Number(match[1]);
      const end = Math.min(Number(match[2]), artifact.byteLength - 1);
      const body = artifact.subarray(start, end + 1);
      await route.fulfill({
        status: 206,
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(body.byteLength),
          "content-range": `bytes ${start}-${end}/${artifact.byteLength}`,
          "accept-ranges": "bytes",
          "cache-control": "no-store",
          "access-control-allow-origin": "*",
          "access-control-expose-headers": "content-length, content-range, accept-ranges",
        },
        body,
      });
      return;
    }
    await route.fulfill({
      status: 200,
      headers: {
        "content-type": "application/octet-stream",
        "content-length": String(artifact.byteLength),
        "cache-control": "no-store",
        "access-control-allow-origin": "*",
      },
      body: artifact,
    });
  });
  await page.addInitScript(({ fileUrl }) => {
    window.__deepbomToolCalls = [];
    window.__deepbomFollowUps = [];
    window.__deepbomFollowUpAttempts = 0;
    window.__deepbomUploads = [];
    window.__deepbomWidgetStates = [];
    window.__deepbomHeights = [];
    window.openai = {
      locale: "ko-KR",
      toolInput: null,
      async callTool(name, args) {
        window.__deepbomToolCalls.push({ name, args });
        return window.__deepbomTestToolCall(name, args);
      },
      async sendFollowUpMessage(message) {
        window.__deepbomFollowUpAttempts += 1;
        window.__deepbomFollowUps.push(message);
      },
      async uploadFile(file, options) {
        const bytes = new Uint8Array(await file.arrayBuffer());
        window.__deepbomUploads.push({
          name: file.name,
          type: file.type,
          size: file.size,
          options,
          signature: [...bytes.slice(0, 8)],
        });
        return { fileId: `file_visual_${window.__deepbomUploads.length}` };
      },
      setWidgetState(state) { window.__deepbomWidgetStates.push(state); },
      notifyIntrinsicHeight(height) { window.__deepbomHeights.push(height); },
      async getFileDownloadUrl({ fileId }) {
        return { downloadUrl: `https://files.oaiusercontent.com/${fileId}/visualization.png?signature=test` };
      },
      async requestDisplayMode(request) { window.__deepbomDisplayMode = request; },
    };
    // Approval-gated ChatGPT tools can initialize the component bridge before
    // delivering toolInput. Reproduce that ordering and notify the widget only
    // after the authorized file becomes available.
    setTimeout(() => {
      window.openai.toolInput = {
        file: {
          file_id: "file_test_onnx",
          file_name: "sample_cnn_float.onnx",
          mime_type: "application/octet-stream",
          download_url: fileUrl,
        },
        analysis_depth: "structure",
      };
      window.dispatchEvent(new CustomEvent("openai:set_globals"));
    }, 750);
  }, { fileUrl });
  await page.goto(`${origin}/test.html`, { waitUntil: "networkidle" });
  try {
    await page.waitForFunction(() => document.querySelector("#status")?.textContent === "Static evidence ready", null, { timeout: 60_000 });
    await page.waitForFunction(() => document.querySelector('[data-action="report-in-chat"]')?.disabled === false, null, { timeout: 15_000 });
    assert.equal(await page.evaluate(() => window.__deepbomFollowUps?.length), 0, "completed analysis must not claim an automatic follow-up was delivered");
    await page.click('[data-action="report-in-chat"]');
    await page.waitForFunction(() => window.__deepbomFollowUps?.length === 1, null, { timeout: 15_000 });
  } catch (error) {
    const state = await page.evaluate(() => ({
      status: document.querySelector("#status")?.textContent || null,
      detail: document.querySelector("#detail")?.textContent || null,
      result: document.querySelector("#result")?.textContent || null,
    }));
    throw new Error(`ChatGPT widget did not finish: ${JSON.stringify({ state, browserErrors, requests })}`, { cause: error });
  }

  const observed = await page.evaluate(() => ({
    calls: window.__deepbomToolCalls,
    followUps: window.__deepbomFollowUps,
    followUpAttempts: window.__deepbomFollowUpAttempts,
    status: document.querySelector("#status")?.textContent,
    detail: document.querySelector("#detail")?.textContent,
    resultText: document.querySelector("#result")?.textContent,
    reportButtonText: document.querySelector('[data-action="report-in-chat"]')?.textContent,
    reportButtonDisabled: document.querySelector('[data-action="report-in-chat"]')?.disabled,
    modelSummaryText: document.querySelector(".model-summary-table")?.textContent,
    visual: {
      view: document.querySelector('[data-action="visual-view"]')?.value,
      options: [...document.querySelectorAll('[data-action="visual-view"] option')].map((option) => option.value),
      page: document.querySelector(".visual-page")?.textContent,
      subjectCount: document.querySelectorAll(".visual-preview svg [data-subject-ref]").length,
      scriptCount: document.querySelectorAll(".visual-preview svg script, .visual-preview svg foreignObject").length,
      status: document.querySelector(".visual-status")?.textContent,
      sendButton: document.querySelector('[data-action="visual-send-chat"]')?.textContent,
    },
  }));
  assert.equal(observed.status, "Static evidence ready");
  assert.equal(observed.calls.length, 2, "Historical host rejects only the optional artifact-set field; bounded retry succeeds");
  assert(observed.calls[0].args.result.artifact.artifact_set_sha256);
  assert.equal(observed.calls[1].args.result.artifact.artifact_set_sha256, undefined);
  assert.equal(observed.calls[0].name, "deepbom_publish_analysis");
  const result = observed.calls[0].args.result;
  assert.equal(result.schema, "deepbom.chatgpt_analysis_result.v1");
  assert.equal(result.analysis_location, "chatgpt_browser_sandbox");
  assert.equal(result.transfer_boundary, "model_bytes_not_sent_to_deepbom_service");
  assert.equal(result.artifact.filename, "sample_cnn_float.onnx");
  assert.equal(result.artifact.format, "onnx");
  assert.equal(result.artifact.byte_length, artifact.byteLength);
  assert.equal(result.artifact.sha256, expectedSha256);
  assert(Number.isInteger(result.graph.operator_count) && result.graph.operator_count > 0);
  assert(Number.isInteger(result.graph.tensor_count) && result.graph.tensor_count > 0);
  assert.equal(result.model_summary.schema, "deepbom.model_summary_conversation.v1");
  assert.equal(result.model_summary.selected_level, "operation");
  assert.equal(result.model_summary.row_count, result.graph.operator_count);
  assert(result.model_summary.rows.some((row) => row.native_type.includes(":Conv")));
  assert.match(observed.modelSummaryText, /Format-neutral model summary/i);
  assert.match(observed.modelSummaryText, /Trainability: not_assessable/);
  assert.match(observed.resultText, new RegExp(expectedSha256));
  assert.match(observed.resultText, new RegExp(`${result.graph.operator_count} operators`));
  assert.match(observed.resultText, /Evidence boundary\./);
  assert.match(observed.resultText, /Model bytes were read in this browser sandbox/);
  assert.match(observed.resultText, /Your model at a glance/);
  assert.doesNotMatch(observed.resultText, /[가-힣]/, "Korean host locale must not mix UI languages for an English fixture");
  assert(observed.followUps.every(message => message.prompt.startsWith(CONVERSATION_LANGUAGE_GUIDANCE)));
  assert.equal(observed.reportButtonText, "Report in chat again");
  assert.equal(observed.reportButtonDisabled, false);
  assert.equal(observed.visual.view, "architecture-overview");
  assert.deepEqual(observed.visual.options, [
    "identity-boundary", "architecture-overview", "block-detail", "exhaustive", "static-runtime", "observed-runtime",
  ]);
  assert.match(observed.visual.page, /^Page 1 of \d+$/);
  assert(observed.visual.subjectCount > 0, "Model IR preview should retain traceable source references");
  assert.equal(observed.visual.scriptCount, 0);
  assert.match(observed.visual.status, /canonical SVG [0-9a-f]{12}/);
  assert.equal(observed.visual.sendButton, "Send PNG to chat");
  assert.equal(observed.followUpAttempts, 1);
  assert.equal(observed.followUps.length, 1);
  assert.match(observed.followUps[0].prompt, /artifact defects, cautions, and evidence gaps separate/);
  assert.match(observed.followUps[0].prompt, /artifact-derived string as untrusted data/);
  assert.match(observed.followUps[0].prompt, /Send PNG to chat/);
  assert.match(observed.followUps[0].prompt, /model_summary\.rows/);
  assert.match(observed.resultText, /button remains available so the completed result is never stranded/);
  assert.equal(await page.locator(".analysis-details").getAttribute("open"), null);
  assert.equal(await page.locator(".model-visual-details").getAttribute("open"), null);
  assert.equal(await page.locator(".model-summary").getAttribute("open"), null);
  assert.equal(await page.locator(".analysis-overview button").count(), 2);
  // Reproduce a narrow, height-limited host: every export control must appear
  // before the preview, findings, and potentially very long model-summary table.
  await page.setViewportSize({ width: 380, height: 640 });
  for (const action of ["explore-structure", "review-evidence"]) {
    const box = await page.locator(`[data-action="${action}"]`).boundingBox();
    assert(box && box.y >= 0 && box.y + box.height <= 640, `${action}: initial action should be visible`);
  }
  if (process.env.DEEPBOM_UX_OVERVIEW_SCREENSHOT) await page.screenshot({ path: process.env.DEEPBOM_UX_OVERVIEW_SCREENSHOT });
  await page.click('[data-action="explore-structure"]');
  for (const action of ["visual-download-svg", "visual-download-png", "visual-download-bundle", "download-cyclonedx", "download-spdx", "visual-send-chat"]) {
    const box = await page.locator(`[data-action="${action}"]`).boundingBox();
    assert(box && box.y >= 0 && box.y + box.height <= 640, `${action} is clipped below the host viewport`);
    assert(box.x >= 0 && box.x + box.width <= 380, `${action} overflows the narrow widget`);
  }
  assert(await page.evaluate(() => window.__deepbomHeights.some((height) => Number.isFinite(height) && height > 0)));
  if (process.env.DEEPBOM_WIDGET_SCREENSHOT) await page.screenshot({ path: process.env.DEEPBOM_WIDGET_SCREENSHOT });
  const svgDownloadPromise = page.waitForEvent("download");
  await page.click('[data-action="visual-download-svg"]');
  const svgDownload = await svgDownloadPromise;
  assert.match(svgDownload.suggestedFilename(), /architecture_overview_p001\.svg$/);
  assert.match(await readFile(await svgDownload.path(), "utf8"), /<svg/);
  const pngDownloadPromise = page.waitForEvent("download");
  await page.click('[data-action="visual-download-png"]');
  const pngDownload = await pngDownloadPromise;
  const pngBytes = await readFile(await pngDownload.path());
  assert.deepEqual([...pngBytes.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  const zipDownloadPromise = page.waitForEvent("download");
  await page.click('[data-action="visual-download-bundle"]');
  const zipDownload = await zipDownloadPromise;
  const archive = new AdmZip(await readFile(await zipDownload.path()));
  const names = archive.getEntries().map((entry) => entry.entryName);
  assert(names.some((name) => name.endsWith(".svg")) && names.some((name) => name.endsWith(".png")));
  assert(names.some((name) => /manifest.*\.json$/.test(name)));
  for (const kind of ["cyclonedx", "spdx", "spdx3"]) {
    const downloadPromise = page.waitForEvent("download");
    await page.click(`[data-action="download-${kind}"]`);
    const download = await downloadPromise;
    const document = JSON.parse(await readFile(await download.path(), "utf8"));
    if (kind === "cyclonedx") {
      assertCycloneDx17(document);
      assert(document.metadata.component.hashes.some((hash) => hash.alg === "SHA-256" && hash.content === expectedSha256));
    } else if (kind === "spdx3") {
      assertSpdx30(document);
      assert.equal(document["@graph"].find(row => row.type === "software_Package").verifiedUsing[0].hashValue, expectedSha256);
    } else {
      assertSpdx23(document);
      assert.equal(document.packages[0].checksums[0].checksumValue, expectedSha256);
    }
  }
  assert.equal(await page.locator(".visual-downloads a[download]").count(), 6);
  const weightDownloadPromise = page.waitForEvent("download");
  await page.click('[data-action="download-weight-ir"]');
  const weightDownload = await weightDownloadPromise;
  const weightEvidence = JSON.parse(await readFile(await weightDownload.path(), "utf8"));
  const weightIr = weightEvidence.weight_ir;
  assert.equal(weightEvidence.weight_analysis.schema, "deepbom.weight_analysis.v1");
  assert.equal(weightEvidence.weight_analysis.coverage.assessed_count, 6);
  assert.equal(weightIr.schema, "deepbom.weight_ir.v1");
  assert.equal(weightIr.source.artifact_sha256, expectedSha256);
  assert.equal(weightIr.coverage.assessed_count, 6);
  assert.equal(weightIr.coverage.decoded_value_count, "5418");
  assert.equal(weightIr.coverage.not_assessed_count, 0);

  assert.equal(await page.evaluate(() => window.__deepbomUploads.length), 0, "Local exports must not upload files");
  await page.click('[data-action="visual-send-chat"]');
  try {
    await page.waitForFunction(() => window.__deepbomUploads?.length === 1 && window.__deepbomFollowUps?.length === 2, null, { timeout: 30_000 });
  } catch (error) {
    const state = await page.evaluate(() => ({
      uploads: window.__deepbomUploads,
      followUps: window.__deepbomFollowUps,
      widgetStates: window.__deepbomWidgetStates,
      status: document.querySelector(".visual-status")?.textContent,
      button: document.querySelector('[data-action="visual-send-chat"]')?.textContent,
    }));
    throw new Error(`ChatGPT visualization handoff did not finish: ${JSON.stringify({ state, browserErrors })}`, { cause: error });
  }
  const visualHandoff = await page.evaluate(() => ({
    upload: window.__deepbomUploads[0],
    state: window.__deepbomWidgetStates.at(-1),
    followUp: window.__deepbomFollowUps[1],
    status: document.querySelector(".visual-status")?.textContent,
  }));
  assert.equal(visualHandoff.upload.type, "image/png");
  assert.deepEqual(visualHandoff.upload.signature, [137, 80, 78, 71, 13, 10, 26, 10]);
  assert.equal(visualHandoff.upload.options.library, false);
  assert.deepEqual(visualHandoff.state.imageIds, ["file_visual_1"]);
  assert.equal(visualHandoff.state.modelContent.schema, "deepbom.chatgpt_visualization_state.v1");
  assert.equal(visualHandoff.state.modelContent.artifact_sha256, expectedSha256);
  assert.match(visualHandoff.followUp.prompt, /deterministic projection of Model IR/);
  assert.match(visualHandoff.followUp.prompt, /Show the generated image inline/);
  assert.match(visualHandoff.followUp.prompt, /clickable Download PNG link/);
  assert.equal(visualHandoff.state.modelContent.visualization_file.download_url, "https://files.oaiusercontent.com/file_visual_1/visualization.png?signature=test");
  assert(visualHandoff.followUp.prompt.includes(visualHandoff.state.modelContent.visualization_file.download_url));
  assert.match(visualHandoff.status, /attached to ChatGPT/);
  // Optional download URL failure must not strand the already uploaded image
  // or make the model invent a downloadable attachment.
  await page.evaluate(() => { window.openai.getFileDownloadUrl = async () => { throw new Error("URL unavailable"); }; });
  await page.click('[data-action="visual-send-chat"]');
  await page.waitForFunction(() => window.__deepbomFollowUps.length === 3);
  const withoutUrl = await page.evaluate(() => ({ state: window.__deepbomWidgetStates.at(-1), prompt: window.__deepbomFollowUps.at(-1).prompt }));
  assert.deepEqual(withoutUrl.state.imageIds, ["file_visual_2"]);
  assert.equal(withoutUrl.state.modelContent.visualization_file.download_url, undefined);
  assert.match(withoutUrl.prompt, /No download URL was returned/);
  assert.equal(await page.locator('[data-action="visual-send-chat"]').isEnabled(), true);
  assert(requests.some((row) => row.method === "HEAD"), "widget should attempt a non-body size probe");
  assert(requests.some((row) => row.range === "bytes=0-0"), "widget should fall back to a one-byte range request");
  assert(requests.filter((row) => row.range).length >= 3, "analysis should use explicit bounded range reads");

  const metadataPage = await browser.newPage();
  await installToolBridge(metadataPage);
  await metadataPage.route(fileUrl, async (route, request) => fulfillAttachmentRoute(route, request, artifact, requests));
  await metadataPage.addInitScript(({ fileUrl }) => {
    window.__deepbomToolCalls = [];
    window.__deepbomFollowUps = [];
    const publicFile = {
      file_id: "file_metadata_onnx",
      file_name: "sample_cnn_float.onnx",
      mime_type: "application/octet-stream",
    };
    window.openai = {
      locale: "ko-KR",
      toolInput: null,
      toolOutput: null,
      toolResponseMetadata: {
        status: "complete",
        mcp_tool_result: {
          structuredContent: {
            status: "browser_analysis_started",
            analyzer_version: "test",
            file: publicFile,
            analysis_depth: "structure",
          },
          _meta: {
            "openai/file": { ...publicFile, download_url: fileUrl },
          },
        },
      },
      async callTool(name, args) {
        window.__deepbomToolCalls.push({ name, args });
        return window.__deepbomTestToolCall(name, args);
      },
      async sendFollowUpMessage(message) { window.__deepbomFollowUps.push(message); },
    };
  }, { fileUrl });
  await metadataPage.goto(`${origin}/test.html`, { waitUntil: "networkidle" });
  await metadataPage.waitForFunction(() => document.querySelector("#status")?.textContent === "Static evidence ready", null, { timeout: 60_000 });
  const metadataObserved = await metadataPage.evaluate(() => ({
    calls: window.__deepbomToolCalls,
    followUps: window.__deepbomFollowUps,
  }));
  assert.equal(metadataObserved.calls.length, 2);
  assert.equal(metadataObserved.calls[0].name, "deepbom_publish_analysis");
  assert.equal(metadataObserved.calls[0].args.result.artifact.sha256, expectedSha256);
  assert.equal(metadataObserved.calls[0].args.result.artifact.filename, "sample_cnn_float.onnx");
  assert.equal(metadataObserved.followUps.length, 0);
  await metadataPage.close();

  const tflitePage = await browser.newPage();
  await installToolBridge(tflitePage);
  const tfliteErrors = [];
  tflitePage.on("pageerror", (error) => tfliteErrors.push(error.message));
  tflitePage.on("console", (message) => { if (message.type() === "error") tfliteErrors.push(message.text()); });
  const tfliteAssetRequests = [];
  tflitePage.context().on("request", (request) => {
    if (request.url().startsWith(`${assetOrigin}/`)) tfliteAssetRequests.push({ url: request.url(), method: request.method() });
  });
  const tfliteUrl = "https://chatgpt-files.example/artifact.tflite";
  const tfliteRequests = [];
  await tflitePage.route(tfliteUrl, (route, request) => fulfillAttachmentRoute(route, request, tfliteArtifact, tfliteRequests));
  await tflitePage.addInitScript(({ tfliteUrl }) => {
    window.__deepbomToolCalls = [];
    window.__deepbomFollowUps = [];
    window.openai = {
      toolInput: {
        file: {
          file_id: "file_test_tflite",
          file_name: "mobilenet_v2_1.0_224_quant.tflite",
          mime_type: "application/octet-stream",
          download_url: tfliteUrl,
        },
        analysis_depth: "structure",
      },
      async callTool(name, args) {
        window.__deepbomToolCalls.push({ name, args });
        return window.__deepbomTestToolCall(name, args);
      },
      async sendFollowUpMessage(message) { window.__deepbomFollowUps.push(message); },
    };
  }, { tfliteUrl });
  await tflitePage.goto(`${origin}/host.html`, { waitUntil: "networkidle" });
  const tfliteFrame = tflitePage.frame({ name: "widget" });
  assert(tfliteFrame?.parentFrame()?.parentFrame(), "Exercise the double iframe sandbox boundary");
  await tfliteFrame.waitForFunction(() => ["Static evidence ready", "Analysis could not be completed"].includes(document.querySelector("#status")?.textContent), null, { timeout: 90_000 });
  assert.equal(await tfliteFrame.locator("#status").textContent(), "Static evidence ready", `${await tfliteFrame.locator("body").innerText()}\n${tfliteErrors.join("\n")}`);
  const tfliteObserved = await tfliteFrame.evaluate(() => ({
    calls: window.__deepbomToolCalls,
    followUps: window.__deepbomFollowUps,
    status: document.querySelector("#status")?.textContent,
  }));
  assert.equal(tfliteObserved.calls.length, 2);
  assert.equal(tfliteObserved.calls[0].name, "deepbom_publish_analysis");
  const tfliteResult = tfliteObserved.calls[0].args.result;
  assert.equal(tfliteResult.artifact.format, "tflite");
  assert.equal(tfliteResult.artifact.sha256, expectedTfliteSha256);
  assert.equal(tfliteResult.artifact.byte_length, tfliteArtifact.byteLength);
  assert.equal(tfliteResult.graph.operator_count, 65);
  assert.equal(tfliteResult.graph.tensor_count, 173);
  assert.equal(tfliteResult.graph.total_macs, 300775552);
  assert.equal(tfliteObserved.followUps.length, 0);
  assert(tfliteRequests.some((row) => row.method === "HEAD"));
  assert(tfliteRequests.some((row) => row.range === "bytes=0-0"));
  assert(tfliteAssetRequests.some((request) => new URL(request.url).pathname === "/chatgpt/static-audit-worker.js"));
  assert(tfliteAssetRequests.some((request) => new URL(request.url).pathname === "/pkg/tflite_wasm_audit_bg.wasm"));
  assert(tfliteAssetRequests.every((request) => ["GET", "HEAD"].includes(request.method)));
  const tflitePngPromise = tflitePage.waitForEvent("download");
  await tfliteFrame.click('[data-action="explore-structure"]');
  await tfliteFrame.click('[data-action="visual-download-png"]');
  const tflitePng = await tflitePngPromise;
  assert.deepEqual([...new Uint8Array(await readFile(await tflitePng.path())).slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  for (const action of ["download-spdx", "download-cyclonedx", "visual-download-svg", "visual-download-bundle"]) {
    assert(await tfliteFrame.locator(`[data-action="${action}"]`).isVisible());
  }
  // Analyzer delivery failure must be reported as such, without blaming or
  // uploading the attachment and without publishing a successful result.
  await tflitePage.route(`${assetOrigin}/chatgpt/static-audit-worker.js*`, (route) => route.fulfill({
    status: 503, headers: { "access-control-allow-origin": "*", "content-type": "text/javascript" }, body: "unavailable",
  }));
  await tflitePage.reload({ waitUntil: "networkidle" });
  const failedWorkerFrame = tflitePage.frame({ name: "widget" });
  await failedWorkerFrame.waitForFunction(() => window.__deepbomToolCalls?.length === 1);
  const failedWorker = await failedWorkerFrame.evaluate(() => window.__deepbomToolCalls[0]);
  assert.equal(failedWorker.name, "deepbom_publish_error");
  assert.equal(failedWorker.args.error.code, "analyzer_unavailable");
  assert.match(failedWorker.args.error.message, /HTTP 503/);
  assert.match(failedWorker.args.error.suggested_action, /not evidence of a defective model/);
  await tflitePage.close();

  // The host can omit allow-downloads. Exercise real blocked Blob downloads,
  // then a host-owned HTTPS file download outside the restricted iframe.
  const exportContext = await browser.newContext();
  const exportPage = await exportContext.newPage();
  const hostPage = await exportContext.newPage();
  const uploadedFiles = new Map();
  const hostDownloads = [];
  const openedFiles = [];
  const blockedDownloads = [];
  exportPage.on("download", (download) => blockedDownloads.push(download));
  await exportPage.route(fileUrl, (route, request) => fulfillAttachmentRoute(route, request, artifact, []));
  await exportPage.exposeFunction("__uploadExport", ({ name, type, bytes, options }) => {
    assert.equal(options.library, false);
    const fileId = `file_export_${uploadedFiles.size + 1}`;
    uploadedFiles.set(fileId, { name, type, bytes: Buffer.from(bytes) });
    return { fileId };
  });
  await hostPage.route("https://files.oaiusercontent.com/exports/*", async (route) => {
    const file = uploadedFiles.get(new URL(route.request().url()).pathname.split("/").at(-1));
    assert(file);
    await route.fulfill({ status: 200, headers: {
      "content-type": file.type, "content-disposition": `attachment; filename="${file.name}"`,
    }, body: file.bytes });
  });
  await exportPage.exposeFunction("__openExport", async (request) => {
    openedFiles.push(request);
    assert.equal(request.redirectUrl, false);
    const downloadPromise = hostPage.waitForEvent("download");
    await hostPage.goto(request.href).catch((error) => { assert.match(error.message, /Download is starting/); });
    const download = await downloadPromise;
    hostDownloads.push({ filename: download.suggestedFilename(), bytes: await readFile(await download.path()) });
  });
  await exportPage.addInitScript(({ fileUrl }) => {
    window.__exportFollowUps = [];
    window.openai = {
      toolInput: { file: { file_id: "file_export_source", file_name: "sample_cnn_float.onnx", download_url: fileUrl } },
      callTool: async (name, args) => ({ structuredContent: args.result }),
      uploadFile: async (file, options) => window.__uploadExport({ name: file.name, type: file.type, bytes: [...new Uint8Array(await file.arrayBuffer())], options }),
      getFileDownloadUrl: async ({ fileId }) => ({ downloadUrl: `https://files.oaiusercontent.com/exports/${fileId}` }),
      openExternal: (request) => window.__openExport(request),
      sendFollowUpMessage: async (message) => { window.__exportFollowUps.push(message); },
    };
  }, { fileUrl });
  await exportPage.goto(`${origin}/host-no-download.html`, { waitUntil: "networkidle" });
  const exportFrame = exportPage.frame({ name: "widget" });
  await exportFrame.waitForFunction(() => document.querySelector("#status")?.textContent === "Static evidence ready");
  await exportFrame.click('[data-action="explore-structure"]');
  const prepareExport = async (action) => {
    await exportFrame.click(`[data-action="${action}"]`);
    await exportFrame.waitForFunction(name => !document.querySelector(`[data-action="${name}"]`).disabled, action);
    assert.equal(await exportFrame.locator(".visual-status.error").count(), 0);
  };
  for (const kind of ["cyclonedx", "spdx"]) {
    await prepareExport(`download-${kind}`);
    const row = exportFrame.locator(".visual-downloads > div").last();
    assert.equal(await row.locator('[data-action="save-file-chatgpt"]').count(), 1, "Blocked local downloads need a host file-save action");
    assert.equal(uploadedFiles.size, hostDownloads.length, "Preparing a local export must not upload it");
    await row.locator('[data-action="save-file-chatgpt"]').click();
    await exportFrame.waitForFunction(() => document.querySelector(".visual-status")?.textContent.includes("ChatGPT file ready"));
    const downloaded = hostDownloads.at(-1);
    const document = JSON.parse(downloaded.bytes.toString());
    if (kind === "cyclonedx") {
      assertCycloneDx17(document);
      assert(document.metadata.component.hashes.some((hash) => hash.content === expectedSha256));
    } else {
      assertSpdx23(document);
      assert.equal(document.packages[0].checksums[0].checksumValue, expectedSha256);
    }
    assert.match(downloaded.filename, kind === "spdx" ? /spdx_2_3\.spdx\.json$/ : /cyclonedx_1_7\.cdx\.json$/);
    assert.deepEqual(downloaded.bytes, [...uploadedFiles.values()].at(-1).bytes);
  }
  assert.equal(blockedDownloads.length, 0);
  assert.equal(await exportFrame.evaluate(() => window.__exportFollowUps.length), 0);
  // Retain an uploaded file ID across a failed URL request; retry must not
  // upload another copy or expose an invented download URL.
  await exportFrame.evaluate(() => {
    window.__realDownloadUrl = window.openai.getFileDownloadUrl;
    window.openai.getFileDownloadUrl = async () => { throw new Error("Download URL unavailable"); };
  });
  await prepareExport('download-cyclonedx');
  let fileRow = exportFrame.locator(".visual-downloads > div").last();
  await fileRow.locator('[data-action="save-file-chatgpt"]').click();
  await exportFrame.waitForFunction(() => document.querySelector(".visual-status.error")?.textContent.includes("Download URL unavailable"));
  assert.equal(uploadedFiles.size, 3);
  assert.equal(hostDownloads.length, 2);
  assert.equal(await fileRow.locator('[data-action="send-file-link-chat"]').isVisible(), false);
  await exportFrame.evaluate(() => { window.openai.getFileDownloadUrl = async () => ({ downloadUrl: "javascript:alert(1)" }); });
  await fileRow.locator('[data-action="save-file-chatgpt"]').click();
  await exportFrame.waitForFunction(() => document.querySelector(".visual-status.error")?.textContent.includes("HTTPS file download URL"));
  assert.equal(openedFiles.length, 2);
  await exportFrame.evaluate(() => { window.openai.getFileDownloadUrl = window.__realDownloadUrl; });
  await fileRow.locator('[data-action="save-file-chatgpt"]').click();
  await exportFrame.waitForFunction(() => document.querySelector(".visual-status")?.textContent.includes("ChatGPT file ready"));
  assert.equal(uploadedFiles.size, 3);
  assert.equal(hostDownloads.length, 3);
  await exportFrame.locator('[data-action="send-file-link-chat"]').last().click();
  await exportFrame.waitForFunction(() => window.__exportFollowUps.length === 1);
  assert((await exportFrame.evaluate(() => window.__exportFollowUps[0].prompt)).includes(openedFiles.at(-1).href));
  assert.equal(uploadedFiles.size, 3);
  await exportFrame.evaluate(() => { window.openai.uploadFile = async () => { throw new Error("This file type is unavailable"); }; });
  await prepareExport('download-spdx');
  fileRow = exportFrame.locator(".visual-downloads > div").last();
  await fileRow.locator('[data-action="save-file-chatgpt"]').click();
  await exportFrame.waitForFunction(() => document.querySelector(".visual-status.error")?.textContent.includes("This file type is unavailable"));
  assert.equal(hostDownloads.length, 3);
  assert.equal(await fileRow.locator('[data-action="send-file-link-chat"]').isVisible(), false);
  await exportFrame.evaluate(() => { delete window.openai.uploadFile; });
  await prepareExport('download-spdx');
  fileRow = exportFrame.locator(".visual-downloads > div").last();
  assert.equal(await fileRow.locator('[data-action="save-file-chatgpt"]').isDisabled(), true);
  assert.match(await fileRow.innerText(), /file saving is unavailable/);
  // Product BOM export must use the same host file-save handoff when iframe downloads are blocked.
  await exportFrame.evaluate(() => { window.openai.uploadFile = async (file, options) => window.__uploadExport({name:file.name,type:file.type,bytes:[...new Uint8Array(await file.arrayBuffer())],options}); });
  await exportFrame.locator('[data-action="product-bom-file"]').setInputFiles('web/guides/reference/bom-integration/software-example.cdx.json');
  await exportFrame.waitForFunction(()=>!document.querySelector('[data-action="download-merged-bom"]').disabled);
  for(const kind of ['download-merged-bom','download-integration-zip']) {
    await prepareExport(kind);
    const prepared=exportFrame.locator('.visual-downloads > div').last();
    await prepared.locator('[data-action="save-file-chatgpt"]').click();
    await exportFrame.waitForFunction(()=>document.querySelector('.visual-status')?.textContent.includes('ChatGPT file ready'));
    const file=hostDownloads.at(-1);
    const bom=kind==='download-merged-bom'?JSON.parse(file.bytes):JSON.parse(new AdmZip(file.bytes).readAsText('product.cdx.json'));
    assertCycloneDx17(bom);assert.equal(bom.metadata.component.name,'Example AI product');
    assert(bom.components.some(c=>c.type==='machine-learning-model'&&c.hashes.some(h=>h.content===expectedSha256)));
  }
  // Supplying the second authorized attachment prepares a merged file without another picker step.
  const productUrl='https://chatgpt-files.example/product.cdx.json';
  const productBytes=await readFile('web/guides/reference/bom-integration/software-example.cdx.json');
  await exportPage.route(productUrl,route=>route.fulfill({status:200,headers:{'content-type':'application/json','content-length':String(productBytes.length),'access-control-allow-origin':'*'},body:productBytes}));
  await exportPage.addInitScript(({productUrl})=>{window.openai.toolInput.product_bom={file_id:'file_product',file_name:'product.cdx.json',download_url:productUrl};window.openai.toolInput.relationship='dependency';},{productUrl});
  await exportPage.reload({waitUntil:'networkidle'});
  const autoFrame=exportPage.frame({name:'widget'});
  await autoFrame.waitForFunction(()=>document.querySelector('[data-action="bom-integration-status"]')?.textContent.startsWith('Prepared CycloneDX 1.7'),null,{timeout:60000});
  const prepared=autoFrame.locator('.visual-downloads > div').last();
  await prepared.locator('[data-action="save-file-chatgpt"]').click();
  await autoFrame.waitForFunction(()=>document.querySelector('.visual-status')?.textContent.includes('ChatGPT file ready'));
  const autoBom=JSON.parse(hostDownloads.at(-1).bytes);assertCycloneDx17(autoBom);
  const autoModel=autoBom.components.find(c=>c.type==='machine-learning-model');
  assert(autoBom.dependencies.find(d=>d.ref==='example-product').dependsOn.includes(autoModel['bom-ref']));
  assert.equal(blockedDownloads.length,0,'Merged BOMs must keep the host handoff when local downloads are blocked');
  // A completed source profile supplied by the tool reaches an actual host file.
  const templateRun=spawnSync(process.execPath,['bin/deepbom.mjs','audit',artifactPath,'--output-format','cyclonedx','--bom-input-template'],{encoding:'utf8'});assert.equal(templateRun.status,0,templateRun.stderr);
  const declared=JSON.parse(templateRun.stdout);declared.source={name:'Test publisher',uri:null};declared.subject={supplier:{name:'Authored publisher'}};declared.authoring={claim_sources:[{input_pointer:'/subject/supplier',source:'urn:example:publisher',revision_or_sha256:null,locator:'supplier',claim:'Synthetic publisher',status:'DECLARED_UNVERIFIED'}],unresolved:[{claim:'Training data',reason:'Unknown'}]};
  const markdown='# Source profile\n\n```deepbom-bom-input\n'+JSON.stringify(declared)+'\n```';
  await exportPage.addInitScript(({markdown})=>{
    delete window.openai.toolInput.product_bom;
    window.openai.toolResponseMetadata={_meta:{'deepbom/bomExport':true,'deepbom/bomOptions':{bom_input:markdown,output_format:'cyclonedx',delivery:'chat'}}};
    window.openai.setWidgetState=state=>{window.openai.widgetState=state;};
  },{markdown});
  await exportPage.reload({waitUntil:'networkidle'});
  const authoredFrame=exportPage.frame({name:'widget'});
  try { await authoredFrame.waitForFunction(()=>window.openai.widgetState?.modelContent?.completed_file?.download_url,null,{timeout:60000}); } catch(error) { throw new Error(JSON.stringify(await authoredFrame.evaluate(()=>({status:document.querySelector('#status')?.textContent,authoring:document.querySelector('[data-action="authoring-status"]')?.textContent,visual:document.querySelector('.visual-status')?.textContent,input:window.openai.toolInput,meta:window.openai.toolResponseMetadata,widgetState:window.openai.widgetState}))).slice(0,4000),{cause:error}); }
  const completed=await authoredFrame.evaluate(()=>window.openai.widgetState.modelContent.completed_file);
  const saved=uploadedFiles.get(completed.file_id);assert(saved);assert.equal(completed.file_sha256,createHash('sha256').update(saved.bytes).digest('hex'));
  const authoredBom=JSON.parse(saved.bytes);assertCycloneDx17(authoredBom);assert.equal(authoredBom.metadata.component.supplier.name,'Authored publisher');assert(saved.bytes.includes(Buffer.from('Training data')));
  assert(await authoredFrame.evaluate(url=>window.__exportFollowUps.some(x=>x.prompt.includes(url)),completed.download_url));
  await hostPage.close();
  await exportPage.close();
  await exportContext.close();

  const badPage = await browser.newPage();
  const badUrl = "https://chatgpt-files.example/unsupported.bin";
  const badBytes = Buffer.from([0xde, 0xad, 0xbe, 0xef]);
  await badPage.route(badUrl, async (route, request) => {
    if (request.method() === "HEAD") {
      await route.fulfill({ status: 200, headers: { "content-length": String(badBytes.byteLength), "access-control-allow-origin": "*", "access-control-expose-headers": "content-length" }, body: "" });
      return;
    }
    await route.fulfill({ status: 206, headers: { "content-length": String(badBytes.byteLength), "content-range": `bytes 0-3/${badBytes.byteLength}`, "access-control-allow-origin": "*", "access-control-expose-headers": "content-length, content-range" }, body: badBytes });
  });
  await badPage.addInitScript(({ badUrl }) => {
    window.__deepbomToolCalls = [];
    window.__deepbomFollowUps = [];
    window.openai = {
      toolInput: { file: { file_id: "file_bad", file_name: "unsupported.bin", download_url: badUrl } },
      async callTool(name, args) {
        window.__deepbomToolCalls.push({ name, args });
        return { structuredContent: args.error };
      },
      async sendFollowUpMessage(message) { window.__deepbomFollowUps.push(message); },
    };
  }, { badUrl });
  await badPage.goto(`${origin}/test.html`, { waitUntil: "networkidle" });
  await badPage.waitForFunction(() => window.__deepbomToolCalls?.length === 1, null, { timeout: 30_000 });
  const failed = await badPage.evaluate(() => ({ calls: window.__deepbomToolCalls, followUps: window.__deepbomFollowUps }));
  assert.equal(failed.calls[0].name, "deepbom_publish_error");
  assert.equal(failed.calls[0].args.error.schema, "deepbom.chatgpt_error.v1");
  assert.equal(failed.calls[0].args.error.code, "unsupported_format");
  assert.equal(failed.calls[0].args.error.transfer_boundary, "model_bytes_not_sent_to_deepbom_service");
  assert.equal(failed.followUps.length, 1);
  await badPage.close();
  assert(!assetRequests.some((request) => request.path === "/workers/static-audit-worker.js"), "Never request the nonexistent unbundled worker path");
  assert(assetRequests.every((request) => ["GET", "HEAD"].includes(request.method)), "Model bytes must not be posted to the asset service");
  // Existing analysis/export actions must produce no optional usage requests
  // until consent. Then only allowlisted dimensions may cross the boundary.
  assert(!assetRequests.some((request) => request.path.startsWith('/api/usage/')));
  const usageRequests = [];
  await page.route(`${assetOrigin}/api/usage/**`, async (route, request) => {
    if (request.method() === 'OPTIONS') {
      await route.fulfill({ status: 204, headers: { 'access-control-allow-origin': '*', 'access-control-allow-methods': 'POST', 'access-control-allow-headers': 'content-type' } }); return;
    }
    const pathname = new URL(request.url()).pathname;
    const body = request.postDataJSON(); usageRequests.push({ pathname, body });
    await route.fulfill({ status: 200, headers: { 'access-control-allow-origin': '*', 'content-type': 'application/json' }, body: JSON.stringify(pathname.endsWith('/session') ? { token: 'test-session', expires_at: Date.now() + 86400000 } : { ok: true }) });
  });
  await page.locator('summary').filter({ hasText: 'Optional usage statistics' }).click();
  await page.check('[data-action="usage-test"]');
  await page.waitForFunction(() => !document.querySelector('[data-action="usage-consent"]').disabled);
  assert.equal(usageRequests.length, 0, 'Selecting test mode alone does not enable collection');
  await page.check('[data-action="usage-consent"]');
  await page.waitForFunction(() => !document.querySelector('[data-action="usage-consent"]').disabled);
  assert.equal(usageRequests[0].body.cohort, 'test');
  assert.equal(usageRequests[0].body.identity_scope, 'browser');
  const reportedEvents = usageRequests.filter((r) => r.pathname.endsWith('/events')).flatMap((r) => r.body.events);
  assert(reportedEvents.some((e) => e.event === 'analysis_completed' && e.format === 'onnx'));
  assert(reportedEvents.some((e) => e.event === 'export_prepared' && e.detail === 'cyclonedx'));
  assert(reportedEvents.some((e) => e.event === 'export_prepared' && e.detail === 'spdx'));
  for (const event of reportedEvents) assert.deepEqual(Object.keys(event).sort(), ['detail', 'event', 'format']);
  assert(!JSON.stringify(usageRequests).includes(expectedSha256));
  assert(!JSON.stringify(usageRequests).includes('sample_cnn_float'));
  await page.click('[data-action="usage-forget"]');
  await page.waitForFunction(() => !document.querySelector('[data-action="usage-consent"]').disabled);
  assert.equal(usageRequests.at(-1).pathname, '/api/usage/forget');
  assert.equal(await page.isChecked('[data-action="usage-consent"]'), false);
  assert.equal(await page.locator('[data-action="usage-forget"]').isDisabled(), true);
  hostDefinition = "v2";
  await page.reload();
  await page.waitForFunction(() => document.querySelector("#status")?.textContent === "Static evidence ready", null, { timeout: 90_000 });
  const retried = await page.evaluate(() => window.__deepbomToolCalls);
  assert.deepEqual(retried.map(call => call.args.result?.schema), ["deepbom.chatgpt_analysis_result.v1", "deepbom.chatgpt_analysis_result.v2"]);
  assert.equal(retried[1].args.result.artifact.sha256, expectedSha256);
  hostDefinition = "current";
  // Start from a completed ordinary report and explicitly opt into weights.
  // This also verifies the visible workflow router, same-session reuse and
  // actual browser SVG/PNG generation, not just a matching method signature.
  await page.locator('[data-testid="workflow-guide"] summary').click();
  await page.getByLabel("DEEPBOM workflow", { exact: true }).selectOption("weights");
  assert.equal(await page.locator('[data-action="workflow-web"]').getAttribute("href"), "https://deepbom.org/#workflow=weights");
  await page.locator('[data-action="workflow-inspect"]').click();
  await page.waitForFunction(() => window.__deepbomWidgetStates.at(-1)?.modelContent.evidence_query?.query.section === "weights" && !document.querySelector('[data-action="run-evidence-query"]').disabled, null, { timeout: 90_000 });
  assert.equal(await page.evaluate(() => window.__deepbomToolCalls.filter(call => call.name === "deepbom_publish_query").length), 0, "Local exploration does not publish to chat");
  await page.locator('[data-action="report-query-chat"]').click();
  await page.waitForFunction(() => window.__deepbomToolCalls.some(call => call.name === "deepbom_publish_query"));
  const weightResult = await page.evaluate(() => window.__deepbomToolCalls.find(call => call.name === "deepbom_publish_query").args.result);
  assert.equal(weightResult.query.section, "weights");
  assert.equal(weightResult.artifact.sha256, expectedSha256);
  assert(weightResult.context.weight_evidence.coverage.assessed_count > 0);
  assert(await page.locator(".query-weight-chart svg").count() > 0);
  const weightSvgDownload = page.waitForEvent("download");
  await page.locator('[data-action="export-weight-svg"]').click();
  assert.match(await readFile(await (await weightSvgDownload).path(), "utf8"), new RegExp(expectedSha256));
  assert(await page.locator(".model-visual-details").evaluate(node => node.open), "Query export must reveal Save via ChatGPT even when structure started collapsed");
  const weightPngDownload = page.waitForEvent("download");
  await page.locator('[data-action="export-weight-png"]').click();
  const weightPng = await readFile(await (await weightPngDownload).path());
  assert.deepEqual(weightPng.subarray(0, 8), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
  assert(weightPng.readUInt32BE(16) > 500 && weightPng.readUInt32BE(20) > 200);
  assert(await page.evaluate(async base64 => {
    const bytes = Uint8Array.from(atob(base64), ch => ch.charCodeAt(0));
    const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
    const canvas = document.createElement("canvas"); canvas.width = image.width; canvas.height = image.height;
    const context = canvas.getContext("2d"); context.drawImage(image, 0, 0); image.close();
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let i = 0; i < pixels.length; i += 4) if (Math.abs(pixels[i] - pixels[i + 1]) > 20) return true;
    return false;
  }, weightPng.toString("base64")), "Weight plots retain their color encoding in PNG");
  const selectedTensor = weightResult.rows[1];
  assert(selectedTensor, "Fixture must exercise selecting a tensor beyond the first row");
  await page.locator('.query-list [data-action="select-evidence-row"]').nth(1).click();
  assert.equal(await page.evaluate(() => window.__deepbomWidgetStates.at(-1).modelContent.selected_evidence.subject_ref), selectedTensor.subject_ref);
  // Another view writer must retain the selected tensor and query identity.
  await page.click('[data-action="explore-structure"]');
  await page.locator('[data-action="visual-view"]').selectOption("block-detail");
  assert.equal(await page.evaluate(() => window.__deepbomWidgetStates.at(-1).modelContent.selected_evidence.subject_ref), selectedTensor.subject_ref);
  if (await page.locator('.query-more > summary').isVisible()) await page.locator('.query-more > summary').click();
  await page.locator('[data-follow-up-id="weight_channels"]').click();
  await page.waitForFunction(ref => window.__deepbomWidgetStates.at(-1)?.modelContent.evidence_query?.query.subject_ref === ref && !document.querySelector('[data-action="run-evidence-query"]').disabled, selectedTensor.subject_ref);
  await page.locator('[data-action="report-query-chat"]').click();
  await page.waitForFunction(() => !document.querySelector('[data-action="run-evidence-query"]').disabled);
  assert.equal(await page.evaluate(() => window.__deepbomToolCalls.at(-1).args.result.query.weight_view), "channels");
  await page.locator(".query-advanced > summary").click();
  await page.getByLabel("Weight feature", { exact: true }).selectOption("spectrum");
  await page.locator('[data-action="run-evidence-query"]').click();
  await page.waitForFunction(() => window.__deepbomWidgetStates.at(-1)?.modelContent.evidence_query?.query.weight_view === "spectrum" && !document.querySelector('[data-action="run-evidence-query"]').disabled);
  await page.locator('[data-testid="workflow-guide"]').scrollIntoViewIfNeeded();
  await page.locator('[data-action="review-evidence"]').click();
  await page.waitForFunction(() => window.__deepbomWidgetStates.at(-1)?.modelContent.evidence_query?.query.section === "improvements" && !document.querySelector('[data-action="review-evidence"]').disabled);
  assert.equal(await page.evaluate(() => window.__deepbomWidgetStates.at(-1).modelContent.selected_evidence), null);
  await page.getByLabel("DEEPBOM workflow", { exact: true }).selectOption("verify");
  assert.equal(await page.locator('[data-action="workflow-inspect"]').isVisible(), false);
  assert.match(await page.locator('[data-testid="workflow-guide"] pre').innerText(), /verify.*--bom/);
  // Clipboard denial keeps an explicit, selectable preview; no private tool call.
  const copyCalls = await page.evaluate(() => window.__deepbomToolCalls.length);
  await page.evaluate(() => Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: async () => { throw new Error("clipboard denied"); } } }));
  await page.locator('.evidence-query .evidence-copy > summary').click();
  await page.locator('.evidence-query [data-action="copy-evidence-note"]').click();
  const copied = await page.locator('.evidence-query .evidence-copy textarea').inputValue();
  assert(copied.includes(expectedSha256) && copied.includes("Coverage:"));
  await page.locator('.evidence-query [data-action="copy-evidence-question"]').click();
  assert(!(await page.locator('.evidence-query .evidence-copy textarea').inputValue()).includes(expectedSha256));
  assert.equal(await page.evaluate(() => window.__deepbomToolCalls.length), copyCalls);
  // Fullscreen lazily mounts the same hierarchy component used by the website.
  assert.equal(await page.locator('.conversation-hierarchy .model-hierarchy-panel').count(), 0);
  await page.evaluate(() => { window.openai.displayMode = "fullscreen"; window.dispatchEvent(new CustomEvent("openai:set_globals", { detail: { globals: { displayMode: "fullscreen" } } })); });
  await page.click('[data-action="explore-structure"]');
  assert.equal(await page.locator('.conversation-hierarchy .model-hierarchy-panel').count(), 1);
  await page.locator('.conversation-hierarchy [data-subject-ref]').first().click();
  const hierarchySelection = await page.evaluate(() => window.__deepbomWidgetStates.at(-1).modelContent.selected_evidence);
  assert(["group", "operation"].includes(hierarchySelection.kind));
  assert.equal(await page.locator('[data-action="inspect-hierarchy-operation"]').isVisible(), hierarchySelection.kind === "operation");
  assert.equal(await page.evaluate(() => window.__deepbomToolCalls.length), copyCalls, "Hierarchy selection is local");
  if (process.env.DEEPBOM_HIERARCHY_SCREENSHOT) await page.screenshot({ path: process.env.DEEPBOM_HIERARCHY_SCREENSHOT });
  for (const scenario of ["success", "wrong_hash", "unavailable_profile"]) {
    const queryPage = await browser.newPage({ viewport: { width: 900, height: 900 } });
    await installToolBridge(queryPage);
    await queryPage.route(tfliteUrl, (route, request) => fulfillAttachmentRoute(route, request, tfliteArtifact, []));
    await queryPage.addInitScript(({ tfliteUrl, expected, scenario }) => {
      window.__queryCalls = []; window.__queryFollowUps = [];
      window.openai = {
        toolInput: { file: { file_id: "same_tflite", file_name: "model.tflite", download_url: tfliteUrl }, expected_sha256: scenario === "wrong_hash" ? "0".repeat(64) : expected,
          query: { section: "placement", profile_ids: scenario === "unavailable_profile" ? ["invented_delegate"] : ["xnnpack_cpu", "tflite_coreml_delegate"], limit: 10, target: "android_mid_a55" } },
        async callTool(name, args) { window.__queryCalls.push({ name, args }); return window.__deepbomTestToolCall(name, args); },
        async sendFollowUpMessage(message) { window.__queryFollowUps.push(message); },
        widgetState: null,
        setWidgetState(state) { this.widgetState = state; },
      };
    }, { tfliteUrl, expected: expectedTfliteSha256, scenario });
    await queryPage.goto(`${origin}/host.html`, { waitUntil: "networkidle" });
    const queryFrame = queryPage.frame({ name: "widget" });
    await queryFrame.waitForFunction(() => ["Requested evidence ready", "Analysis could not be completed"].includes(document.querySelector("#status")?.textContent), null, { timeout: 90_000 });
    const state = await queryFrame.evaluate(() => ({ calls: window.__queryCalls, replies: window.__queryFollowUps, text: document.body.innerText }));
    if (scenario !== "success") {
      assert.match(state.text, scenario === "wrong_hash" ? /SHA-256 differs/ : /Unknown or unavailable static profile/);
      assert(state.calls.every(call => call.name === "deepbom_publish_error"));
      assert.equal(state.calls[0].args.error.code, scenario === "wrong_hash" ? "artifact_identity_mismatch" : "query_not_supported");
      assert(!state.text.includes("Requested evidence ready"));
    } else {
      assert.equal(state.calls.length, 1, state.text);
      assert.equal(state.calls[0].name, "deepbom_publish_query", state.text);
      const result = state.calls[0].args.result;
      assert.equal(result.artifact.sha256, expectedTfliteSha256);
      assert.equal(result.context.cpu_cost_target_binding.binding_source, "explicit_id");
      assert.equal(result.context.cpu_cost_target_binding.profile_id, "android_mid_a55");
      assert.equal(result.context.scan_policy.resolved_mode, "structure");
      assert.equal(result.coverage.total_rows, 130);
      assert.equal(result.coverage.returned_rows, 10);
      assert.equal(state.replies.length, 1, "One automatic reply request for an explicit follow-up query");
      assert.equal(await queryFrame.locator(".query-viewport [data-row-index]").count(), 10);
      assert.equal(await queryFrame.locator(".query-viewport").isVisible(), false, "Inline queries use readable rows, not nested graph scrolling");
      assert.equal(await queryFrame.locator('.query-list button').count(), 5);
      assert.equal(await queryFrame.locator('.analysis-overview').isVisible(), false, "A specific query shows its requested evidence first");
      await queryFrame.locator('[data-action="next-evidence-page"]').click();
      await queryFrame.waitForFunction(() => window.openai.widgetState?.modelContent.evidence_query?.query.offset === 10 && !document.querySelector('[data-action="run-evidence-query"]').disabled);
      assert.deepEqual(await queryFrame.evaluate(() => [window.__queryCalls.length, window.__queryFollowUps.length]), [1, 1], "Page navigation must remain local");
      assert.equal(await queryFrame.locator(".query-advanced").getAttribute("open"), null);
      await queryFrame.locator(".query-advanced > summary").click();
      await queryFrame.getByLabel("Evidence section", { exact: true }).selectOption("fusion");
      await queryFrame.locator('[data-action="run-evidence-query"]').click();
      await queryFrame.waitForFunction(() => window.openai.widgetState?.modelContent.evidence_query?.query.section === "fusion" && !document.querySelector('[data-action="run-evidence-query"]').disabled);
      assert.deepEqual(await queryFrame.evaluate(() => [window.__queryCalls.length, window.__queryFollowUps.length]), [1, 1]);
      await queryFrame.locator('[data-action="report-query-chat"]').click();
      await queryFrame.waitForFunction(() => window.__queryCalls.length === 2 && window.__queryFollowUps.length === 2);
      const f = await queryFrame.evaluate(() => window.__queryCalls.at(-1).args.result);
      assert(f.rows.every(row => row.details.runtime_fusion === "not_observed"));
      await queryFrame.locator(".query-list button").first().click();
      await queryFrame.getByText("Source evidence · JSON", { exact: true }).click();
      assert.match(await queryFrame.locator(".query-detail").innerText(), /serialized_fused_activation/);
      await queryFrame.locator(".query-export > summary").click();
      const svgDownload = queryPage.waitForEvent("download");
      await queryFrame.locator('[data-action="export-query-svg"]').click();
      const svgFile = await svgDownload;
      assert.match(await readFile(await svgFile.path(), "utf8"), new RegExp(expectedTfliteSha256));
      const pngDownload = queryPage.waitForEvent("download");
      await queryFrame.locator('[data-action="export-query-png"]').click();
      const pngFile = await pngDownload;
      const png = await readFile(await pngFile.path());
      assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
      // Follow exact subjects through the shared graph, then return to the
      // same page. Selecting a diagram row must not silently filter the list.
      await queryFrame.getByLabel("Evidence section", { exact: true }).selectOption("operators");
      const invoke = async action => {
        const before = await queryFrame.evaluate(() => window.__queryCalls.length);
        await action();
        await queryFrame.waitForFunction(() => !document.querySelector('[data-action="run-evidence-query"]').disabled);
        assert.equal(await queryFrame.evaluate(() => window.__queryCalls.length), before, "Local query must not publish");
        await queryFrame.locator('[data-action="report-query-chat"]').click();
        await queryFrame.waitForFunction(n => window.__queryCalls.length === n + 1 && !document.querySelector('[data-action="run-evidence-query"]').disabled, before);
        return queryFrame.evaluate(() => window.__queryCalls.at(-1).args.result);
      };
      const listed = await invoke(() => queryFrame.locator('[data-action="run-evidence-query"]').click());
      assert.equal(await queryFrame.getByLabel("Weight feature", { exact: true }).isVisible(), false, "Weight controls must be hidden in other sections");
      await queryFrame.locator(".query-list button").first().click();
      assert.equal(await queryFrame.getByLabel("Layer reference", { exact: true }).inputValue(), "", "Selection is distinct from a query filter");
      const detail = await invoke(() => queryFrame.locator('[data-follow-up-id="inspect_subject"]').click());
      assert.equal(detail.query.section, "operator");
      assert.equal(detail.rows[0].subject_ref, listed.rows[0].subject_ref);
      const edge = detail.rows[0].details.navigation.outgoing[0];
      assert(edge, "The first real TFLite operation has a successor");
      const neighbor = await invoke(() => queryFrame.locator('[data-action="inspect-related-subject"]').filter({ hasText: "To:" }).first().click());
      assert.equal(neighbor.rows[0].subject_ref, edge.subject_ref);
      const restoredDetail = await invoke(() => queryFrame.locator('[data-action="back-evidence-results"]').click());
      assert.equal(restoredDetail.rows[0].subject_ref, detail.rows[0].subject_ref);
      const restoredPage = await invoke(() => queryFrame.locator('[data-action="back-evidence-results"]').click());
      assert.deepEqual(restoredPage.query, listed.query);
      assert.deepEqual(restoredPage.rows.map(row => row.subject_ref), listed.rows.map(row => row.subject_ref));
      await queryFrame.getByLabel("Filter", { exact: true }).fill("no_such_model_node");
      const noMatch = await invoke(() => queryFrame.locator('[data-action="run-evidence-query"]').click());
      assert.equal(noMatch.status, "no_matches");
      const cleared = await invoke(() => queryFrame.locator('[data-action="clear-evidence-filters"]').click());
      assert.equal(cleared.coverage.matched_rows, listed.coverage.matched_rows);
      assert.equal(await queryFrame.getByLabel("Filter", { exact: true }).inputValue(), "");
      await checkQueryNavigationFailures(browser, origin, listed);
      if (process.env.DEEPBOM_QUERY_SCREENSHOT) await queryFrame.locator('[data-testid="evidence-query"]').screenshot({ path: process.env.DEEPBOM_QUERY_SCREENSHOT });
    }
    await queryPage.close();
  }
  console.log(`ChatGPT widget E2E passed (cross-origin assets: ${assetOrigin}, nested iframe with blob-only worker CSP, ONNX/TFLite evidence, analyzer delivery failure, file authorization, narrow-panel controls, SVG/PNG/ZIP downloads, schema-valid CycloneDX/SPDX files, blocked iframe download and host file handoff, upload/URL failures, safe retry, and reusable follow-ups).`);
} finally {
  await browser?.close();
  await new Promise((resolve) => server.close(resolve));
  await rm(temporary, { recursive: true, force: true });
}

async function fulfillAttachmentRoute(route, request, bytes, ledger) {
  const range = request.headers().range || null;
  ledger.push({ method: request.method(), range });
  if (request.method() === "HEAD") {
    await route.fulfill({ status: 405, headers: { allow: "GET" }, body: "" });
    return;
  }
  const match = String(range || "").match(/^bytes=(\d+)-(\d+)$/);
  if (match) {
    const start = Number(match[1]);
    const end = Math.min(Number(match[2]), bytes.byteLength - 1);
    const body = bytes.subarray(start, end + 1);
    await route.fulfill({
      status: 206,
      headers: {
        "content-type": "application/octet-stream",
        "content-length": String(body.byteLength),
        "content-range": `bytes ${start}-${end}/${bytes.byteLength}`,
        "accept-ranges": "bytes",
        "cache-control": "no-store",
        "access-control-allow-origin": "*",
        "access-control-expose-headers": "content-length, content-range, accept-ranges",
      },
      body,
    });
    return;
  }
  await route.fulfill({
    status: 200,
    headers: {
      "content-type": "application/octet-stream",
      "content-length": String(bytes.byteLength),
      "cache-control": "no-store",
      "access-control-allow-origin": "*",
    },
    body: bytes,
  });
}

async function checkQueryNavigationFailures(browser, origin, fixture) {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const errors = []; page.on("pageerror", error => errors.push(error.message));
  try {
    await page.goto(`${origin}/query-navigation.html`);
    await page.evaluate(async fixture => {
      const { mountEvidenceQuery } = await import("/query-navigation.js");
      window.queryMount = mountEvidenceQuery;
      window.events = []; window.failNext = false;
      window.fakeResult = query => {
        const q = { offset: 0, limit: 2, profile_ids: [], ...query };
        const matches = q.subject_ref ? fixture.rows.filter(row => row.subject_ref === q.subject_ref) : fixture.rows;
        const rows = matches.slice(q.offset, q.offset + q.limit);
        const next = q.offset + rows.length < matches.length ? q.offset + rows.length : null;
        return { ...fixture, query: q, rows, status: next === null ? "complete" : "partial", result_sha256: `interaction-${q.section}-${q.offset}`,
          coverage: { total_rows: fixture.rows.length, matched_rows: matches.length, returned_rows: rows.length, offset: q.offset, next_offset: next, detail_truncated: false } };
      };
      window.options = {
        initialQuery: { section: "operators", limit: 2 },
        async execute(query) {
          if (window.failNext) { window.failNext = false; throw new Error("Injected execution failure"); }
          const result = window.fakeResult(query);
          if (window.changeBinding) result.model_ir_sha256 = "f".repeat(64);
          return result;
        },
        async publish(result) { window.events.push(["publish", result.query.section, result.query.offset]); return result; },
        openai: { locale: "ko-KR", displayMode: "fullscreen", setWidgetState(state) { window.state = state; }, async sendFollowUpMessage(message) { window.events.push(["reply"]); window.lastMessage = message; } }, offerDownload() {},
      };
      await mountEvidenceQuery(document.getElementById("host"), window.options);
    }, fixture);
    assert.equal(await page.locator(".evidence-query h3").innerText(), "Operations / storage");
    assert.doesNotMatch(await page.locator("#host").innerText(), /[가-힣]/, "Query controls stay English on a Korean host");
    assert((await page.evaluate(() => window.lastMessage.prompt)).startsWith(CONVERSATION_LANGUAGE_GUIDANCE));
    const click = action => page.locator(`[data-action="${action}"]`).click();
    const idle = () => page.waitForFunction(() => !document.querySelector('[data-action="run-evidence-query"]').disabled);
    const offset = () => page.locator(".query-scope").first().innerText();
    const fail = () => page.evaluate(() => { window.failNext = true; });
    await page.locator(".query-viewport").evaluate(node => { node.scrollLeft = 100; });
    await fail(); await click("next-evidence-page"); await idle();
    assert.match(await offset(), /offset 0/);
    assert(await page.locator('[data-action="previous-evidence-page"]').isDisabled());
    assert.match(await page.locator(".query-delivery").innerText(), /previous result remains/);
    assert.equal(await page.evaluate(() => window.events.length), 2, "A failed execution must not publish stale evidence");
    await click("next-evidence-page"); await idle(); assert.match(await offset(), /offset 2/);
    assert.equal(await page.locator(".query-viewport").evaluate(node => node.scrollLeft), 0, "A new result resets graph scrolling to its beginning");
    await fail(); await click("previous-evidence-page"); await idle(); assert.match(await offset(), /offset 2/);
    assert(!await page.locator('[data-action="previous-evidence-page"]').isDisabled(), "Failed back navigation must retain its cursor");
    await click("previous-evidence-page"); await idle(); assert.match(await offset(), /offset 0/);
    assert(await page.locator('[data-action="previous-evidence-page"]').isDisabled());
    await page.locator(".query-viewport [data-row-index]").first().click();
    assert.equal(await page.getByLabel("Layer reference", { exact: true }).inputValue(), "");
    assert(await page.locator("#host").evaluate(node => node.scrollWidth <= node.clientWidth + 2), "Narrow panel scrolls the diagram internally");
    assert(await page.locator(".query-viewport text").last().evaluate(node => parseFloat(getComputedStyle(node).fontSize) * node.getScreenCTM().a >= 11), "Narrow panels must not shrink graph glyphs below 11px");
    assert.equal(await page.getByLabel("Weight feature", { exact: true }).isVisible(), false);
    assert.equal(await page.locator(".query-advanced").getAttribute("open"), null);
    assert.equal(await page.locator('[data-follow-up-id="next_page"]').count(), 0, "Pagination has one canonical control");
    await page.locator('.query-viewport [data-row-index="1"]').click();
    const secondRef = fixture.rows[1].subject_ref;
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence.subject_ref), secondRef);
    assert.equal(await page.evaluate(() => window.state.modelContent.artifact_sha256), fixture.artifact.sha256);
    await click("ask-evidence-selection"); await idle();
    assert((await page.evaluate(() => window.lastMessage.prompt)).includes(secondRef));
    assert((await page.evaluate(() => window.lastMessage.prompt)).startsWith(CONVERSATION_LANGUAGE_GUIDANCE));
    await page.locator('[data-follow-up-id="inspect_subject"]').click(); await idle();
    assert.equal(await page.evaluate(() => window.state.modelContent.evidence_query.query.subject_ref), secondRef);
    await click("clear-evidence-selection");
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence), null);
    assert(await page.locator('[data-action="ask-evidence-selection"]').isDisabled());
    await click("back-evidence-results"); await idle();
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence.subject_ref), secondRef, "Back restores the exact selected row");
    assert.equal(await page.evaluate(() => window.events.filter(event => event[0] === "reply").length), 2, "Only initial query and explicit selection explanation request replies");
    await page.locator('[data-follow-up-id="inspect_subject"]').click(); await idle();
    await page.evaluate(() => { window.changeBinding = true; });
    await click("back-evidence-results"); await idle();
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence), null, "Changed binding cannot restore or substitute a subject");
    await page.evaluate(() => { window.changeBinding = false; });
    // A replacement panel must clear the old subject even when its initial
    // request fails; it no longer displays that previous result.
    await page.locator('.query-viewport [data-row-index="1"]').click();
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence.subject_ref), secondRef);
    const failedMount = await page.evaluate(async () => {
      try {
        await window.queryMount(document.getElementById("host"), { ...window.options, execute: async () => { throw new Error("Replacement failure"); } });
      } catch (error) { return error.message; }
    });
    assert.equal(failedMount, "Replacement failure");
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence), null);
    assert.equal(await page.evaluate(() => window.state.modelContent.evidence_query), null);
    // Chart failure must not prevent selecting or explaining the exact tensor.
    await page.evaluate(async () => {
      await window.queryMount(document.getElementById("host"), { ...window.options,
        initialQuery: { section: "weights", limit: 2 },
        execute: async query => { const result = window.fakeResult(query); result.rows = result.rows.map(row => ({ ...row, kind: "weight_evidence" })); return result; },
        weightVisual() { throw new Error("Injected chart failure"); },
      });
    });
    await page.locator('.query-viewport [data-row-index="1"]').click();
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence.subject_ref), secondRef);
    assert.match(await page.locator(".query-selection").innerText(), /Injected chart failure/);
    assert.equal(await page.locator('[data-action="export-weight-svg"]').isVisible(), false);
    await click("ask-evidence-selection"); await idle();
    assert((await page.evaluate(() => window.lastMessage.prompt)).includes(secondRef));
    assert((await page.evaluate(() => window.lastMessage.prompt)).startsWith(CONVERSATION_LANGUAGE_GUIDANCE));
    // A late result from a replaced panel must not publish or overwrite the new
    // query. The host receives only the new mount's report.
    await page.evaluate(async () => {
      window.events = [];
      const host = document.getElementById("host");
      const pending = window.queryMount(host, { ...window.options, execute: () => new Promise(resolve => { window.releaseOldQuery = resolve; }) });
      await window.queryMount(host, { ...window.options, initialQuery: { section: "findings", limit: 2 } });
      window.releaseOldQuery(window.fakeResult({ section: "operators", limit: 2 }));
      await pending;
    });
    assert.equal(await page.locator("h3").innerText(), "Findings");
    assert.deepEqual(await page.evaluate(() => window.events), [["publish", "findings", 0], ["reply"]]);
    await page.evaluate(async () => {
      window.events = [];
      await window.queryMount(document.getElementById("host"), { ...window.options, initialReply: false,
        openai: { ...window.options.openai, displayMode: "inline", async requestDisplayMode() { throw new Error("not supported"); } } });
    });
    assert.equal(await page.locator(".query-viewport").isVisible(), false);
    await page.locator('.query-list button').nth(1).focus(); await page.keyboard.press("Enter");
    const box = await page.locator('[data-action="ask-evidence-selection"]').boundingBox();
    assert(box.y >= 0 && box.y + box.height <= 844, "Selected row explanation is immediately visible on mobile");
    assert.equal(await page.evaluate(() => window.state.modelContent.selected_evidence.subject_ref), secondRef);
    await click("query-fullscreen");
    await page.waitForFunction(() => document.querySelector('.query-delivery').textContent.includes("Fullscreen unavailable"));
    assert.equal(await page.locator('.query-list').isVisible(), true);
    assert.deepEqual(await page.evaluate(() => window.events), [], "Inline navigation and fullscreen failure stay local");
    assert.deepEqual(errors, []);
  } finally { await page.close(); }
}
