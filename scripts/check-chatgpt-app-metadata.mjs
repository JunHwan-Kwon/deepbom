import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { ANALYZER_SEMANTIC_VERSION } from "../web/lib/app-config.js";
import { AGENT_CONTRACT, EVIDENCE_CONTRACT } from "../bin/deepbom-public-contract-versions.mjs";
// Public metadata is distributed without the private hosted-server runtime.
// Private deployment checks also bind these declarations to that runtime.
const CHATGPT_MCP_CONTRACT = existsSync("worker/chatgpt-mcp.js")
  ? (await import("../worker/chatgpt-mcp.js")).CHATGPT_MCP_CONTRACT
  : null;

const page = await readFile("web/chatgpt/index.html", "utf8");
const setupPage = await readFile("web/get-started/index.html", "utf8");
const privacy = await readFile("web/legal/privacy.html", "utf8");
const terms = await readFile("web/legal/terms.html", "utf8");
const support = await readFile("web/legal/support.html", "utf8");
const icon = await readFile("web/chatgpt/deepbom-app-icon.svg", "utf8");
const directoryIcon = await readFile("docs/chatgpt-app/assets/deepbom-directory-icon-512.png");
const composerIcon = await readFile("docs/chatgpt-app/assets/deepbom-composer-icon-256.png");
const readme = await readFile("docs/chatgpt-app/README.md", "utf8");
const profile = JSON.parse(await readFile("docs/chatgpt-app/submission-profile.json", "utf8"));
const evals = JSON.parse(await readFile("docs/chatgpt-app/evals.json", "utf8"));
const portalSubmission = JSON.parse(await readFile("chatgpt-app-submission.json", "utf8"));
const packageDocument = JSON.parse(await readFile("package.json", "utf8"));
const forbiddenStandardsText = /CycloneDX\s*2\.0|cyclonedx-20|WG activity|pullrequestreview-|(?:issues|pull)\/\d{2,}/i;

assert.equal(ANALYZER_SEMANTIC_VERSION, packageDocument.version);
assert.match(page, /rel="canonical" href="https:\/\/deepbom\.org\/chatgpt\/"/);
assert.match(page, /application\/ld\+json/);
assert.match(page, /https:\/\/deepbom\.org\/mcp/);
assert.match(page, /deepbom-app-icon\.svg/);
const directoryUrl = "https://chatgpt.com/plugins/plugin_asdk_app_6aa8935a002c8191a3b3d80407716bbb";
for (const source of [page, setupPage]) {
  assert.ok(source.includes(`href="${directoryUrl}"`), "ChatGPT setup must link to the public listing");
  assert.doesNotMatch(source, /Directory review pending|Connect during review|Public discovery in ChatGPT begins only after/);
}
for (const prompt of ["attached ONNX model", "tensor encodings", "runtime latency or accuracy"]) assert.ok(page.includes(prompt));

for (const [source, label] of [[privacy, "privacy"], [terms, "terms"], [support, "support"]]) {
  assert.match(source, new RegExp(`<title>[^<]+\\| DEEPBOM</title>`), `${label} page lacks product identity`);
  assert.doesNotMatch(source, forbiddenStandardsText, `${label} page exposes standards-development material`);
}
assert.match(privacy, /does not fetch or retain the file/);
assert.match(privacy, /bounded result to the conversation/);
for (const disclosure of ["Data used and purposes", "Sharing and sale", "Retention", "User choices and controls"]) {
  assert.match(privacy, new RegExp(disclosure), `privacy page lacks ${disclosure}`);
}
assert.match(privacy, /no more than seven days/);
assert.match(privacy, /does not sell personal data or analysis results/);
assert.match(terms, /do not establish measured runtime behavior/);
assert.match(support, /Tool discovery alone is not a completed analysis/);

assert.equal(profile.schema, "deepbom.chatgpt_plugin_submission.v1");
assert.equal(profile.name, "DEEPBOM Artifact Evidence");
assert.equal(profile.package_manifest, "https://github.com/JunHwan-Kwon/deepbom/blob/main/plugin.json");
assert.equal(profile.endpoint, "https://deepbom.org/mcp");
assert.equal(profile.engine_version_at_validation, packageDocument.version);
assert.deepEqual(profile.agent_contract, AGENT_CONTRACT);
assert.deepEqual(profile.evidence_contract, EVIDENCE_CONTRACT);
assert.equal(profile.listing_status, "not_submitted_or_approved_by_this_file");
assert.equal(profile.icon_url, "https://deepbom.org/web/chatgpt/deepbom-app-icon.svg");
assert([...profile.short_description].length <= 30);
assert.match(profile.data_flow.model_bytes, /not fetched or retained/);
assert.equal(evals.schema, "deepbom.chatgpt_plugin_evals.v1");
assert(evals.positive.length >= 5);
assert(evals.negative.length >= 4);
assert(evals.answer_invariants.length >= 5);
assert(evals.positive.some((row) => row.expected_tool === "deepbom_capabilities"));
assert(evals.positive.filter((row) => row.expected_tool === "deepbom_analyze_file").length >= 4);
assert(evals.positive.filter((row) => row.class === "indirect").length >= 3);
assert(evals.positive.filter((row) => row.class === "indirect").every((row) => !/deepbom/i.test(row.prompt)));
assert(evals.negative.every((row) => row.class === "negative"));
assert.doesNotMatch(`${readme}\n${JSON.stringify(profile)}\n${JSON.stringify(evals)}`, forbiddenStandardsText);
assert.match(icon, /^<svg/);
assert.doesNotMatch(icon, /<script|javascript:|(?:href|xlink:href)=["']https?:/i, "App icon must remain a self-contained passive SVG.");
assertPng(directoryIcon, 512, "directory icon");
assertPng(composerIcon, 256, "composer icon", 10_000);

const toolNames = ["deepbom_analyze_file", "deepbom_capabilities", "deepbom_publish_analysis", "deepbom_publish_error", "deepbom_query_file", "deepbom_publish_query", "deepbom_workflow_guide", "deepbom_open_lineage", "deepbom_library_lookup", "deepbom_request_model", "deepbom_contribute_result", "deepbom_export_bom"];
if (CHATGPT_MCP_CONTRACT) assert.deepEqual(CHATGPT_MCP_CONTRACT.tools.map((tool) => tool.name), toolNames);
for (const tool of (CHATGPT_MCP_CONTRACT?.tools || []).filter(tool => tool.name.startsWith("deepbom_publish_"))) {
  assert.deepEqual(tool._meta.ui.visibility, ["app"]);
  assert.equal(tool._meta["openai/visibility"], "private");
}

// The submission portal currently requires this legacy Apps SDK URI literally,
// even though the public endpoint redirects to the Plugins schema endpoint.
assert.equal(portalSubmission.$schema, "https://developers.openai.com/apps-sdk/schemas/chatgpt-app-submission.v1.json");
assert.equal(portalSubmission.schema_version, 1);
assert.equal(portalSubmission.app_info.display_name, profile.name);
assert.equal(portalSubmission.app_info.subtitle, profile.short_description);
assert([...portalSubmission.app_info.subtitle].length <= 30);
assert(portalSubmission.app_info.description.length <= 4000);
assert.equal(portalSubmission.app_info.category, "DEVELOPER_TOOLS");
assert.equal(portalSubmission.test_cases.length, 5);
assert.equal(portalSubmission.negative_test_cases.length, 3);
assert.deepEqual(Object.keys(portalSubmission.tools), toolNames);
for (const imported of Object.values(portalSubmission.tools)) {
  for (const key of ["readOnlyHint", "openWorldHint", "destructiveHint"]) assert.equal(typeof imported.annotations[key], "boolean");
  for (const value of Object.values(imported.justifications)) assert.match(value, /\S/);
}
for (const tool of CHATGPT_MCP_CONTRACT?.tools || []) {
  const imported = portalSubmission.tools[tool.name];
  assert(imported, `portal import is missing ${tool.name}`);
  assert.deepEqual(imported.annotations, {
    readOnlyHint: tool.annotations.readOnlyHint,
    openWorldHint: tool.annotations.openWorldHint,
    destructiveHint: tool.annotations.destructiveHint,
  });
  for (const value of Object.values(imported.justifications)) assert.match(value, /\S/);
}
for (const testCase of portalSubmission.test_cases) {
  assert.match(testCase.description, /\S/);
  assert.match(testCase.user_prompt, /\S/);
  assert.match(testCase.tools_triggered, /\S/);
  assert.match(testCase.expected_output, /\S/);
  for (const url of testCase.file_attachment_urls || []) {
    assert.match(url, /^https:\/\/raw\.githubusercontent\.com\/JunHwan-Kwon\/deepbom\/[0-9a-f]{40}\//);
  }
}
for (const testCase of portalSubmission.negative_test_cases) {
  assert.match(testCase.description, /\S/);
  assert.match(testCase.user_prompt, /\S/);
  assert.equal(testCase.tools_triggered, null);
  assert.match(testCase.expected_output, /\S/);
}
assert.doesNotMatch(JSON.stringify(portalSubmission), forbiddenStandardsText);
assert.match(portalSubmission.app_info.description, /follow-up/i);
assert(portalSubmission.test_cases.some(test => test.tools_triggered.includes("deepbom_query_file")));
const chatGptSkill = await readFile("docs/chatgpt-app/skills/deepbom-artifact-evidence/SKILL.md", "utf8");
assert.match(chatGptSkill, /deepbom_query_file/);
assert.match(chatGptSkill, /next_offset/);

console.log(`ChatGPT app metadata passed (listing, legal/support pages, evals, discovery and tool declarations${CHATGPT_MCP_CONTRACT ? ", hosted-runtime binding and tool visibility" : "; hosted-runtime checks run in private deployment CI"}).`);

function assertPng(bytes, expectedSize, label, maximumBytes = 5 * 1024 * 1024) {
  assert.deepEqual(bytes.subarray(0, 8), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), `${label} is not PNG`);
  assert.equal(bytes.readUInt32BE(16), expectedSize, `${label} width mismatch`);
  assert.equal(bytes.readUInt32BE(20), expectedSize, `${label} height mismatch`);
  assert(bytes.length <= maximumBytes, `${label} exceeds ${maximumBytes} bytes`);
}
