import assert from "node:assert/strict";
import { readFile, mkdir } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { chromium } from "playwright";
import { launchChromium } from "./browser-launch.mjs";
import { createStaticTestServer } from "./static-test-server.mjs";

const root = process.cwd(), built = process.argv.includes("--dist"), serveRoot = built ? path.join(root, "dist") : root;
const output = path.join(root, ".local-validation/structure-ide", built ? "dist" : ".");
await mkdir(output, { recursive: true });
const modelPath = path.join(output, "onnx.json");
const p = spawnSync(process.execPath, ["bin/deepbom.mjs", "graph", "web/samples/sample_cnn_float.onnx", "--output-format", "json", "-o", modelPath], { encoding: "utf8" });
assert.equal(p.status, 0, p.stderr);
const model = JSON.parse(await readFile(modelPath)).model_ir;
const server = createStaticTestServer(serveRoot); await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await launchChromium(chromium);
const errors = [];
try {
  const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
  page.on("pageerror", error => { errors.push(error.message); console.error(error.message); });
  await page.route(`${origin}/editor`, route => route.fulfill({ contentType: "text/html", body: `<!doctype html><html data-theme="light"><head><link rel="stylesheet" href="/web/styles.css"><link rel="stylesheet" href="/web/research-theme.css"><link rel="stylesheet" href="/web/structure-ide.css"></head><body style="padding:24px;margin:0"><div id="host"></div></body></html>` }));
  await page.goto(`${origin}/editor`);
  await page.evaluate(async model => {
    // This isolated host must perform the same readiness handshake as main.js
    // before synchronous structure edits invoke shared shape calculations.
    const { initializeNumericalWasm } = await import("/web/lib/numerical-wasm.js");
    await initializeNumericalWasm();
    const { createModelStructureEditor } = await import("/web/lib/model-structure-editor.js");
    window.editor = createModelStructureEditor(); window.model = model;
    window.editor.sync(document.getElementById("host"), model);
  }, model);
  const host = page.locator("#host");
  await host.locator(".se-node").first().waitFor();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length);
  const codeBox = await host.locator(".se-text-panel").boundingBox(), canvasBox = await host.locator(".se-viewport").boundingBox();
  assert(codeBox.x >= canvasBox.x + canvasBox.width - 1 && Math.abs(codeBox.y - canvasBox.y) < 2, "Code starts beside the graph on desktop");
  await host.getByLabel('Code panel width').evaluate(node => { node.value = '60'; node.dispatchEvent(new Event('input')); });
  assert((await host.locator('.se-text-panel').boundingBox()).width > codeBox.width, 'Code panel can expand without rerendering the draft');
  await host.getByLabel('Code panel width').evaluate(node => { node.value = '46'; node.dispatchEvent(new Event('input')); });
  await host.getByLabel('Find a layer').fill('Conv');
  assert.equal(await host.locator('.se-layer-list button').count(), 2);
  await host.locator('.se-layer-list button').first().click();
  assert.equal(await host.getByLabel('Find a layer').inputValue(), 'Conv', 'Selection preserves the search');
  await host.getByLabel('Find a layer').fill('');
  await host.getByLabel('Mermaid structure code').evaluate(node => { node.scrollTop = 100; node.dispatchEvent(new Event('scroll')); });
  const priorCodeScroll = await host.getByLabel('Mermaid structure code').evaluate(node => node.scrollTop);
  await host.getByRole('button', { name: 'Arrange', exact: true }).click();
  assert.equal(await host.getByLabel('Mermaid structure code').evaluate(node => node.scrollTop), priorCodeScroll, 'Layout updates preserve code scroll');
  assert.equal(await host.locator('.se-code-lines').evaluate(node => node.scrollTop), priorCodeScroll, 'Line numbers follow code scrolling');
  await host.getByRole('button', { name: 'Focus mode', exact: true }).click();
  assert(await host.evaluate(node => node.classList.contains('se-expanded')));
  assert.equal(await host.getAttribute('aria-modal'), 'true');
  await host.getByRole('button', { name: 'Exit focus', exact: true }).press('Escape');
  assert(!(await host.evaluate(node => node.classList.contains('se-expanded'))));
  await page.waitForFunction(() => document.querySelector(".se-wire")?.getAttribute("d")?.includes("L"));
  await host.getByRole("button", { name: "+ Add", exact: true }).click();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 1);
  const inputValue = model.program.programs[0].input_value_refs[0];
  const source = host.locator("[data-output-value]").filter({ hasText: "input" }).first();
  const node = host.locator(".se-node.is-selected");
  // Real pointer drag, followed by keyboard-accessible click-to-connect.
  const sourceBox = await source.boundingBox(), targetBox = await node.locator("[data-input-port]").first().boundingBox();
  assert(sourceBox && targetBox);
  await page.mouse.move(sourceBox.x + sourceBox.width / 2, sourceBox.y + sourceBox.height / 2); await page.mouse.down();
  await page.mouse.move(targetBox.x + targetBox.width / 2, targetBox.y + targetBox.height / 2, { steps: 12 }); await page.mouse.up();
  if (await host.getByLabel("Input 0 connection", { exact: true }).inputValue() !== inputValue) {
    await page.screenshot({ path: path.join(output, "drag-failure.png"), fullPage: true });
    console.error("Drag hit targets", await page.evaluate(({ sourceBox, targetBox }) => [sourceBox, targetBox].map(box => ({ box, target: document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2)?.outerHTML.slice(0, 600) })), { sourceBox, targetBox }));
  }
  assert.equal(await host.getByLabel("Input 0 connection", { exact: true }).inputValue(), inputValue);
  await source.click(); await host.locator(".se-node.is-selected [data-input-port]").nth(1).click();
  if (await host.getByLabel("Input 1 connection", { exact: true }).inputValue() !== inputValue) {
    await page.screenshot({ path: path.join(output, "click-failure.png"), fullPage: true });
    console.error("Click connection failure", await host.locator(".se-inspector").innerText(), await host.locator('[role="alert"]').allTextContents());
  }
  assert.equal(await host.getByLabel("Input 1 connection", { exact: true }).inputValue(), inputValue);
  assert.match(await host.locator(".se-node.is-selected .se-node-contract").innerText(), /FLOAT32/);
  const dimensions = await host.locator(".se-summary").innerText(); assert.match(dimensions, /9 → 10/);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  assert.equal(await host.getByLabel("Input 1 connection", { exact: true }).inputValue(), "");
  await host.getByRole("button", { name: "Redo", exact: true }).click();
  assert.equal(await host.getByLabel("Input 1 connection", { exact: true }).inputValue(), inputValue);
  const firstOp = model.program.operations[0], firstOutput = model.program.ports.find(p => p.id === firstOp.output_port_refs[0]).value_ref;
  await host.getByLabel("Input 1 connection", { exact: true }).selectOption(firstOutput);
  assert.match(await host.locator(".se-inspector").innerText(), /cannot broadcast/);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  const textarea = host.getByLabel("Mermaid structure code");
  const originalText = await textarea.inputValue();
  assert.match(originalText, /n9\["Add"\]/, "Graph additions immediately update code");
  const rewired = originalText.replace(/n\d+ -->\|out 0 : output 0\| o0/, "n0 -->|out 0 : output 0| o0");
  assert.notEqual(rewired, originalText);
  await textarea.fill(rewired);
  assert.match(await host.locator(".se-sync-status").innerText(), /pending/);
  assert.equal(await host.getByLabel("Model output 0 binding", { exact: true }).inputValue(), model.program.programs[0].output_value_refs[0], "Typing alone does not mutate graph");
  await textarea.press('Control+Enter');
  assert.equal(await host.getByLabel("Model output 0 binding", { exact: true }).inputValue(), firstOutput);
  assert.equal(await textarea.evaluate(node => node.scrollLeft), 0, 'Applied code returns to a readable horizontal position');
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  assert.equal(await textarea.inputValue(), originalText, "Code follows graph undo");
  await host.getByRole("button", { name: "Redo", exact: true }).click();
  assert.equal(await host.getByLabel("Model output 0 binding", { exact: true }).inputValue(), firstOutput);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  const beforeDiff = await host.locator(".se-diff").innerText();
  await textarea.fill(originalText.replace(/v\d+ -->\|out 0 : in 0\| n0/, "n0 -->|out 0 : in 0| n0"));
  await host.getByRole("button", { name: "Apply code to graph", exact: true }).click();
  assert.match(await host.getByRole("alert").innerText(), /cycle/);
  assert.equal(await host.locator(".se-diff").innerText(), beforeDiff, "Invalid code leaves graph and history unchanged");
  await replaceCodeFromGraph(host);
  await textarea.fill(originalText + '\nclick n0 "javascript:alert(1)"');
  await host.getByRole("button", { name: "Apply code to graph", exact: true }).click();
  assert.match(await host.getByRole("alert").innerText(), /syntax/);
  assert.match(await host.getByLabel("Mermaid structure code").inputValue(), /javascript/, "Rejected text must stay editable");
  await replaceCodeFromGraph(host);
  assert.equal(await textarea.inputValue(), originalText);
  assert.equal(await host.getByRole("alert").count(), 0);
  await textarea.fill(rewired);
  await host.getByRole("button", { name: "Save project", exact: true }).click();
  assert.match(await host.getByRole("alert").innerText(), /pending/);
  await host.getByRole("button", { name: "Hide code", exact: true }).click();
  await host.getByRole("button", { name: "Show code", exact: true }).click();
  await host.getByRole("button", { name: "Arrange", exact: true }).click();
  assert.equal(await textarea.inputValue(), rewired);
  assert.doesNotMatch(await host.locator(".se-sync-status").innerText(), /Conflict/, "Layout-only changes do not conflict");
  await host.getByLabel("Layer name", { exact: true }).fill("Graph edit during code draft");
  await host.getByLabel("Layer name", { exact: true }).press("Tab");
  assert.equal(await textarea.inputValue(), rewired, "Graph edit preserves unapplied code");
  assert.match(await host.locator(".se-sync-status").innerText(), /Conflict/);
  await host.getByRole("button", { name: "Apply code to graph", exact: true }).click();
  assert.match(await host.getByRole("alert").innerText(), /Graph changed/);
  assert.equal(await host.getByLabel("Layer name", { exact: true }).inputValue(), "Graph edit during code draft");
  await replaceCodeFromGraph(host);
  assert.match(await textarea.inputValue(), /Graph edit during code draft/);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  assert.equal(await textarea.inputValue(), originalText);
  await host.getByLabel("Model output 0 binding", { exact: true }).selectOption(inputValue);
  assert.match(await textarea.inputValue(), /v\d+ -->\|out 0 : output 0\| o0/, "Model output edits appear in code");
  assert.match(await host.locator(".se-diff").innerText(), /Model output bindings/);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  const download = page.waitForEvent("download");
  await host.getByRole("button", { name: "Save project", exact: true }).click();
  const file = await download, projectFile = path.join(output, "candidate.json"); await file.saveAs(projectFile);
  const exported = JSON.parse(await readFile(projectFile)); assert.equal(exported.source_model_ir_sha256, model.model_ir_sha256);
  await host.getByRole("button", { name: "Reset", exact: true }).click();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length);
  await host.locator('input[type="file"]').setInputFiles(projectFile);
  await page.waitForFunction(count => document.querySelectorAll(".se-node").length === count, model.program.operations.length + 1);
  await host.getByRole('button', { name: 'Save candidate', exact: true }).click();
  const pendingCandidate = (await textarea.inputValue()) + '\n%% keep this draft';
  await textarea.fill(pendingCandidate);
  await host.getByRole('button', { name: 'Candidate 1', exact: true }).click();
  assert.match(await host.getByRole('alert').innerText(), /pending/);
  await host.getByRole('button', { name: 'Reset', exact: true }).click();
  assert.equal(await textarea.inputValue(), pendingCandidate, 'Candidate/reset cannot discard unapplied code');
  await replaceCodeFromGraph(host);
  // A slow file read must not replace edits made after Open project started.
  await page.evaluate(() => {
    const original = File.prototype.text;
    File.prototype.text = async function () { const value = await original.call(this); await new Promise(resolve => { window.finishProjectRead = resolve; }); return value; };
    window.restoreProjectRead = () => { File.prototype.text = original; };
  });
  await host.locator('input[type="file"]').setInputFiles([]);
  await host.locator('input[type="file"]').setInputFiles(projectFile);
  await page.waitForFunction(() => window.finishProjectRead);
  await host.getByLabel('Layer name', { exact: true }).fill('Edit during file read');
  await host.getByLabel('Layer name', { exact: true }).press('Tab');
  await page.evaluate(() => { window.restoreProjectRead(); window.finishProjectRead(); });
  await host.getByRole('alert').filter({ hasText: 'workspace changed' }).waitFor();
  assert.equal(await host.getByLabel('Layer name', { exact: true }).inputValue(), 'Edit during file read');
  await host.locator('.se-viewport').focus(); await host.locator('.se-viewport').press('Control+z');
  assert.notEqual(await host.getByLabel('Layer name', { exact: true }).inputValue(), 'Edit during file read', 'Graph undo shortcut restores the prior edit');
  // Palette snippets create layers only on explicit code sync, in one undo step.
  const reluCard = host.locator(".se-template-card").filter({ has: page.getByRole("button", { name: "+ ReLU", exact: true }) });
  await reluCard.getByRole("button", { name: "Insert code", exact: true }).click();
  await reluCard.getByRole("button", { name: "Insert code", exact: true }).click();
  assert.match(await textarea.inputValue(), /relu_1\["ReLU"\]:::template_ReLU/);
  assert.match(await textarea.inputValue(), /relu_2\["ReLU"\]:::template_ReLU/);
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 1);
  await host.getByRole("button", { name: "Apply code to graph", exact: true }).click();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 3);
  assert.match(await host.locator(".se-node.is-selected .se-node-contract").innerText(), /FLOAT32/);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  await host.getByRole('button', { name: 'Locate in code', exact: true }).click();
  assert.match(await textarea.evaluate(node => node.value.slice(node.selectionStart, node.selectionEnd)), /n0\[/, 'Selected layer can be located in code');
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 1);
  await host.getByRole("button", { name: "Redo", exact: true }).click();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 3);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  // Browser clipboard restrictions still expose a selectable, usable snippet.
  await page.evaluate(() => { navigator.clipboard.writeText = async () => { throw new Error("Clipboard blocked for test"); }; });
  await host.locator(".se-node-head").first().press("Enter");
  const stateBeforeCopy = await host.getByLabel("Input 1 connection", { exact: true }).inputValue();
  await host.getByRole("button", { name: "Copy layer code", exact: true }).click();
  const copiedCode = await host.getByLabel("Layer code to copy").inputValue();
  assert.match(copiedCode, /:::copy_n0/);
  assert.match(await host.locator(".se-text-panel").innerText(), /Clipboard unavailable/);
  await textarea.fill(`${await textarea.inputValue()}\n${copiedCode}`);
  await host.getByRole("button", { name: "Apply code to graph", exact: true }).click();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 2);
  assert.equal(await host.getByLabel("Input 1 connection", { exact: true }).inputValue(), stateBeforeCopy);
  const codeDownload = page.waitForEvent("download");
  await host.getByRole("button", { name: "Save project", exact: true }).click();
  const codeFile = path.join(output, "code-candidate.json"); await (await codeDownload).saveAs(codeFile);
  await host.getByRole("button", { name: "Reset", exact: true }).click();
  await host.locator('input[type="file"]').setInputFiles(codeFile);
  await page.waitForFunction(count => document.querySelectorAll(".se-node").length === count, model.program.operations.length + 2);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  assert.equal(await host.locator(".se-node").count(), model.program.operations.length + 1);
  // Labels from model/user data remain literal DOM text.
  await host.getByLabel("Layer name", { exact: true }).fill('<img src=x onerror="alert(1)">');
  await host.getByLabel("Layer name", { exact: true }).press("Tab");
  assert.equal(await host.locator(".se-node img").count(), 0);
  await host.getByRole("button", { name: "Undo", exact: true }).click();
  await page.screenshot({ path: path.join(output, "structure-light.png"), fullPage: true });
  await page.evaluate(() => { document.documentElement.dataset.theme = "dark"; });
  await page.evaluate(async () => {
    // Capture settled colors rather than an intermediate light/dark transition.
    getComputedStyle(document.querySelector('.se-text-panel textarea')).backgroundColor;
    await Promise.all(document.getAnimations().map(animation => animation.finished.catch(() => {})));
  });
  const darkColors = await host.locator('.se-text-panel textarea').evaluate(node => {
    const style = getComputedStyle(node);
    const probe = document.createElement('span'); probe.style.color = style.getPropertyValue('--ink'); probe.style.background = style.getPropertyValue('--surface'); node.parentElement.append(probe);
    const expected = getComputedStyle(probe), matches = style.color === expected.color && style.backgroundColor === expected.backgroundColor;
    probe.remove(); return matches;
  });
  assert(darkColors, "Code editor follows the settled dark theme tokens");
  await page.screenshot({ path: path.join(output, "structure-dark.png"), fullPage: true });
  await page.setViewportSize({ width: 320, height: 740 });
  assert((await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)) <= 1, "320px editor document overflow");
  await page.setViewportSize({ width: 390, height: 844 });
  assert((await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)) <= 1, "Mobile document overflow");
  await host.getByRole('button', { name: 'Focus mode', exact: true }).click();
  const mobilePanels = await host.locator('.se-grid').evaluate(node => ({ client: node.clientHeight, scroll: node.scrollHeight }));
  assert(mobilePanels.scroll <= mobilePanels.client + 1, 'Focus mode does not clip stacked mobile panels');
  await host.getByRole('button', { name: 'Exit focus', exact: true }).click();
  await page.screenshot({ path: path.join(output, "structure-mobile.png"), fullPage: true });
  await page.setViewportSize({ width: 1500, height: 1100 });
  await host.evaluate(node => { node.style.width = '700px'; });
  const embeddedCode = await host.locator('.se-text-panel').boundingBox(), embeddedGraph = await host.locator('.se-viewport').boundingBox();
  assert(embeddedCode.y >= embeddedGraph.y + embeddedGraph.height - 1, 'Embedded narrow workspace uses its container width');
  await host.evaluate(node => { node.style.removeProperty('width'); });
  assert.deepEqual(await page.evaluate(() => window.model), model, "Source evidence unchanged after all interactions");
  const nestedPath = path.join(output, "nested.json");
  const nestedRun = spawnSync(process.execPath, ["bin/deepbom.mjs", "graph", "scripts/fixtures/onnx_recursive_scope.onnx", "--output-format", "json", "-o", nestedPath], { encoding: "utf8" });
  assert.equal(nestedRun.status, 0, nestedRun.stderr);
  const nested = JSON.parse(await readFile(nestedPath)).model_ir;
  await page.evaluate(m => window.editor.sync(document.getElementById("host"), m), nested);
  const region = host.getByLabel("Graph region", { exact: true });
  const firstRegion = await region.inputValue(), otherRegion = nested.program.regions.find(r => r.id !== firstRegion).id;
  const pending = (await textarea.inputValue()) + "\n%% Preserve this draft";
  await textarea.fill(pending);
  await region.selectOption(otherRegion); await region.selectOption(firstRegion);
  assert.equal(await textarea.inputValue(), pending, "Per-region code survives navigation");
  await page.evaluate(m => window.editor.sync(document.getElementById("host"), m), nested);
  assert.equal(await textarea.inputValue(), pending, "Host refresh preserves code");
  await page.evaluate(() => window.editor.sync(document.getElementById("host"), null));
  await page.evaluate(m => window.editor.sync(document.getElementById("host"), m), model);
  assert.doesNotMatch(await textarea.inputValue(), /Preserve this draft/, "New artifact cannot inherit another model's text");
  // Integration: real app, normal file selection and format navigation.
  await page.setViewportSize({ width: 1500, height: 1100 });
  await page.goto(`${origin}/web/`, { waitUntil: "domcontentloaded" });
  await page.locator("#dropzone").dispatchEvent("pointerdown");
  await page.locator("#fileInput").focus();
  await page.waitForFunction(() => document.querySelector("#status")?.textContent.includes("Ready"), null, { timeout: 180000 });
  const agreement = page.locator("#agreementBackdrop");
  if (await agreement.isVisible()) {
    const checkboxes = agreement.locator('input[type="checkbox"]'); for (let i = 0; i < await checkboxes.count(); i++) await checkboxes.nth(i).check();
    await agreement.getByRole("button").last().click();
  }
  await page.locator("#fileInput").setInputFiles(path.join(root, "web/samples/sample_cnn_float.onnx"));
  await page.waitForFunction(() => !document.querySelector("#runAudit")?.disabled);
  await page.locator("#runAudit").click();
  try {
    await page.waitForFunction(() => document.querySelector("#redesignPanel .se-node"), null, { timeout: 120000 });
  } catch (error) {
    console.error("App analysis state", await page.locator('#status').innerText(), await page.locator('#redesignPanel').innerText(), await page.locator('[role="alert"]').allTextContents());
    await page.screenshot({ path: path.join(output, "app-analysis-failure.png"), fullPage: true });
    throw error;
  }
  await page.locator('[data-workflow-step="audit"]').click();
  if (!await page.locator('#advancedToolsDisclosure').evaluate(node => node.open)) {
    await page.locator('#advancedToolsDisclosure > summary').click();
  }
  await page.locator('[data-workflow-step="redesign"]').click();
  await page.locator("#redesignPanel .se-viewport").waitFor({ state: "visible" });
  await page.waitForFunction(() => [...document.querySelectorAll("#redesignPanel .se-wire")].some(p => !p.getAttribute("d").startsWith("M0,0")));
  await page.locator("#redesignPanel").screenshot({ path: path.join(output, "redesign-onnx-web.png") });
  assert.equal(await page.getByRole('button', { name: 'Open source block scenario', exact: true }).count(), 0, 'ONNX cannot borrow the TFLite scenario engine');
  await page.locator('#fileInput').setInputFiles(path.join(root, 'web/samples/mobilenet_v2_1.0_224_quant.tflite'));
  await page.waitForFunction(() => !document.querySelector('#runAudit')?.disabled);
  await page.locator('#runAudit').click();
  await page.waitForFunction(() => document.querySelector('#redesignPanel .se-source-strip')?.textContent.includes('mobilenet_v2'));
  await page.locator('[data-workflow-step="audit"]').click();
  if (!await page.locator('#advancedToolsDisclosure').evaluate(node => node.open)) {
    await page.locator('#advancedToolsDisclosure > summary').click();
  }
  await page.locator('[data-workflow-step="redesign"]').click();
  const redesign = page.locator('#redesignPanel');
  await page.waitForFunction(() => document.querySelector('#redesignPanel .se-wire-group'));
  const readRouting = () => redesign.evaluate(host => {
    const scene = host.querySelector('.se-scene'), s = scene.getBoundingClientRect();
    const zoom = scene.getBoundingClientRect().width / parseFloat(scene.style.width);
    const boxes = [...host.querySelectorAll('.se-node')].map(node => { const b = node.getBoundingClientRect(); return { x: (b.x - s.x) / zoom, y: (b.y - s.y) / zoom, w: b.width / zoom, h: b.height / zoom }; });
    let crossings = 0;
    for (const path of host.querySelectorAll('.se-wire')) {
      const length = path.getTotalLength();
      for (let t = 0; t <= length; t += 3) { const p = path.getPointAtLength(t); if (boxes.some(b => p.x > b.x + 1 && p.x < b.x + b.w - 1 && p.y > b.y + 1 && p.y < b.y + b.h - 1)) crossings++; }
    }
    return { crossings, blocked: host.querySelectorAll('.is-blocked').length, routed: host.querySelectorAll('.se-wire-group.is-routed').length, wires: host.querySelectorAll('.se-wire').length, inputs: host.querySelectorAll('.se-data-inputs [data-input-port]').length };
  });
  const routing = await readRouting();
  assert.equal(routing.crossings, 0, 'MobileNet paths avoid every layer card, including rounded corners');
  assert.equal(routing.blocked, 0); assert(routing.routed > 0, 'Residual connections have dedicated outside routes');
  assert.equal(routing.wires, routing.inputs, 'Routing preserves every bound data input connection');
  await redesign.getByRole('button', { name: 'Trace selected', exact: true }).click();
  assert.equal(await redesign.getByRole('button', { name: 'Trace selected', exact: true }).getAttribute('aria-pressed'), 'true');
  await redesign.getByRole('button', { name: 'Trace selected', exact: true }).click();
  await redesign.locator('.se-node-head').nth(8).press('Enter');
  await redesign.locator('.se-viewport').evaluate(node => { node.scrollTop = 1050; });
  await redesign.locator('.se-viewport').screenshot({ path: path.join(output, 'structure-wires-tflite.png') });
  await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'dark'));
  await redesign.locator('.se-viewport').screenshot({ path: path.join(output, 'structure-wires-tflite-dark.png') });
  await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'light'));
  const layerHead = await redesign.locator('.se-node-head').nth(8).boundingBox();
  await page.mouse.move(layerHead.x + 30, layerHead.y + 20); await page.mouse.down();
  await page.mouse.move(layerHead.x + 115, layerHead.y + 20, { steps: 8 }); await page.mouse.up();
  for (const action of [null, '+', '−', 'Arrange']) {
    if (action) await redesign.getByRole('button', { name: action, exact: true }).click();
    await page.waitForFunction(() => document.querySelector('#redesignPanel .se-wire-group'));
    const moved = await readRouting();
    assert.equal(moved.crossings, 0, `No card crossings after ${action || 'node drag'}`);
    assert.equal(moved.blocked, 0); assert.equal(moved.wires, routing.wires);
  }
  await redesign.locator('.se-viewport').evaluate(node => { node.scrollTop = 0; });
  const sourceCount = await redesign.locator('.se-node').count();
  await redesign.getByRole('button', { name: '+ Identity', exact: true }).click();
  assert.equal(await redesign.getByRole('button', { name: 'Open source block scenario', exact: true }).count(), 0, 'A new layer has no original source block');
  await redesign.locator('.se-node-head').first().press('Enter');
  const sourceCode = redesign.getByLabel('Mermaid structure code');
  const retainedText = (await sourceCode.inputValue()) + '\n%% retain draft across source scenarios';
  await sourceCode.fill(retainedText);
  await redesign.getByRole('button', { name: 'Open source block scenario', exact: true }).click();
  await redesign.locator('.xr-redesign-status-dock').waitFor();
  assert.match(await redesign.innerText(), /Original TFLite source/);
  await redesign.getByRole('button', { name: 'Structure IDE', exact: true }).click();
  assert.equal(await redesign.locator('.se-node').count(), sourceCount + 1, 'Switching to source scenarios preserves the graph draft');
  assert.equal(await sourceCode.inputValue(), retainedText, 'Switching to source scenarios preserves pending code');
  assert.match(await redesign.locator('.se-source-context').innerText(), /do not include Structure IDE edits/);
  await replaceCodeFromGraph(redesign);
  await redesign.screenshot({ path: path.join(output, 'redesign-tflite-source-workflow.png') });
  assert.deepEqual(errors, []);
  console.log(`Structure IDE browser passed: side-by-side live code, both sync directions, template insertion, native copy/paste, clipboard fallback, atomic rejection, conflict/draft preservation, drag wiring, undo/redo, project reload, light/dark/mobile and ONNX Web navigation. Artifacts: ${output}`);
} finally { await browser.close(); await new Promise(resolve => server.close(resolve)); }

async function replaceCodeFromGraph(container) {
  const text = container.locator('.se-code-input');
  const before = await text.inputValue();
  await container.getByRole('button', {name:'Replace code from graph',exact:true}).click();
  const confirm = container.getByRole('button', {name:'Confirm replacing code draft',exact:true});
  if (await confirm.count()) {
    assert.equal(await text.inputValue(), before, 'Pending edits remain until replacement is confirmed');
    await confirm.click();
  }
}
