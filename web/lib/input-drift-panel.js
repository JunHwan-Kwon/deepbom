import {driftOutputText, top1Text} from './drift-output.js';
import { ANALYZER_BUILD_COMMIT, ANALYZER_BUNDLE_CONTENT_SHA256 } from "./build-metadata.js";
import { ANALYZER_SEMANTIC_VERSION } from "./app-config.js";
import { inputDriftAvailability, runInputDrift } from "./input-drift.js";

export function createInputDriftPanel({ getState, runtime, sha256Hex, onResult, onChange }) {
  const byId = id => document.getElementById(id);
  const action = byId("perturbationPanelAction"), cancel = byId("inputDriftCancel"), note = byId("runtimeBasinPanelNote"), status = byId("inputDriftStatus"), resultPanel = byId("inputDriftResult"), download = byId("inputDriftDownload");
  let abort = null, result = null, generation = 0, extendedBusy = false;
  const element = (tag, text) => { const e = document.createElement(tag); e.textContent = text; return e; };
  function sync() {
    const state = getState();
    const availability = inputDriftAvailability(state.analysis, state.payloadLoaded);
    action.hidden = !availability.ready;
    action.disabled = Boolean(abort) || extendedBusy || !availability.ready;
    action.textContent = abort ? "Running local check…" : result ? "Run input drift again" : "Run input drift";
    action.setAttribute("aria-busy", String(Boolean(abort)));
    note.textContent = availability.reason;
    cancel.hidden = !abort;
    byId("advancedDriftAction").disabled = Boolean(abort) || extendedBusy;
    byId("advancedDriftControls").hidden = !availability.ready || state.analysis?.format !== 'tflite';
    const shortcut=byId('summaryInputDrift');
    if(shortcut) {shortcut.dataset.available=String(availability.ready);shortcut.hidden=!availability.ready||document.body.dataset.workspace!=='input';}
  }
  function render(value) {
    resultPanel.replaceChildren(element("h3", "Measured output changes"), element("p", "Zero baseline → alternating input changes. Other inputs stay fixed."));
    const grid = element("div", ""); grid.className = "deepbom-grid";
    for (const output of value.outputs) {
      const card = element("article", ""); card.className = "deepbom-metric";
      card.append(element("span", output.name || `Output ${output.index + 1}`), element("strong", driftOutputText(output)), element("p", `${output.unit} · ${output.count.toLocaleString()} values · maximum change ${output.max_abs.toPrecision(4)}`));
      if (output.top1) card.append(element('p',top1Text(output.top1)));
      if (output.real_unavailable) card.append(element('p',output.real_unavailable));
      if (output.relative_rms !== null) card.append(element("p", `RMS change / baseline RMS: ${output.relative_rms.toPrecision(3)}. Descriptive ratio, not a quality grade.`));
      grid.append(card);
    }
    const first = value.inputs[0];
    resultPanel.append(grid, element("p", `${first.changed_values.toLocaleString()} of ${first.total_values.toLocaleString()} input values changed; ${first.clipped_coordinates} requested changes clipped at the input code limits.`), element("p", "Observed for this synthetic input only; no accuracy or release verdict."));
    const details = element("details", ""); details.append(element("summary", "Protocol, timing and file identity"), element("pre", JSON.stringify({ protocol: value.protocol, model: value.model, inputs: value.inputs, timing: value.timing }, null, 2))); resultPanel.append(details);
    resultPanel.hidden = false; download.hidden = false;
  }
  async function run() {
    if (abort || extendedBusy) return null;
    const state = getState(); if (!inputDriftAvailability(state.analysis, state.payloadLoaded).ready) { sync(); return null; }
    const id = ++generation; const controller = new AbortController(); abort = controller;
    result = null; resultPanel.hidden = true; download.hidden = true; onResult(null); sync();
    try {
      const value = await runInputDrift({ analysis: structuredClone(state.analysis), modelBytes: state.bytes.slice(), runtime, sha256Hex, signal: controller.signal, onProgress: text => { if (generation === id) status.textContent = text; } });
      if (generation !== id || getState().analysis !== state.analysis) return null;
      value.analyzer = { version: ANALYZER_SEMANTIC_VERSION, commit: ANALYZER_BUILD_COMMIT, bundle_sha256: ANALYZER_BUNDLE_CONTENT_SHA256 };
      result = value; render(value); status.textContent = "Local input drift complete. Two runs recorded."; onResult(value); return value;
    } catch (error) {
      if (generation !== id) return null;
      status.textContent = controller.signal.aborted ? "Stopped. No completed result was recorded." : "This runtime could not complete the local check. Static inspection is still available.";
      if (!controller.signal.aborted) { const details = element("details", ""); details.append(element("summary", "Execution details"), element("pre", error.message)); resultPanel.replaceChildren(details); resultPanel.hidden = false; }
      return null;
    } finally { if (generation === id) { abort = null; sync(); onChange(); } }
  }
  function reset() { generation++; abort?.abort(); abort = null; result = null; status.textContent = ""; resultPanel.hidden = true; resultPanel.replaceChildren(); download.hidden = true; sync(); }
  byId('summaryInputDrift')?.addEventListener('click', () => {
    document.querySelector('[data-workflow-step="runtime_basin"][data-navigation-role="tool"]')?.click();
    action.scrollIntoView({block:'center'}); action.focus();
  });
  action.addEventListener("click", run);
  cancel.addEventListener("click", () => { abort?.abort(); status.textContent = "Stopping after the current runtime operation…"; cancel.disabled = true; });
  download.addEventListener("click", () => { if (!result) return; const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2) + "\n"], { type: "application/json" })); const a = element("a", ""); a.href = url; a.download = `input-drift-${result.model.sha256.slice(0,12)}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); });
  const synchronize = () => { cancel.disabled = false; sync(); };
  return { sync: synchronize, run, reset, setExtendedBusy(value) { extendedBusy = value; sync(); }, getResult: () => result };
}
