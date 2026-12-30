import { mountArtifactEntry, setArtifactEntryPhase } from './lib/artifact-entry.js';
mountArtifactEntry();
if (/^#(?:about-title|faq|use-cases|use-case-(?:deployment|optimization|comparison|samd))$/.test(location.hash)) location.replace("/about/" + location.hash);

let appPromise = null;
let appLoaded = false;
let appLoadAttempt = 0;
let replayingFileChange = false;
let replayingInteraction = false;
let replayingDrop = false;

const MAX_APP_LOAD_ATTEMPTS = 3;
const APP_LOAD_RETRY_DELAYS_MS = [0, 150, 600];
const APP_RELOAD_SESSION_KEY = "deepbom.bootstrap.module-reload.v1";
const APP_RELOAD_COOLDOWN_MS = 30_000;

function loadApp() {
  appPromise ||= importApplication(appLoadAttempt).then((module) => {
    appLoaded = true;
    clearReloadMarker();
    return module;
  }).catch(async (error) => {
    appPromise = null;
    appLoadAttempt += 1;
    if (!isTransientModuleFetchFailure(error)) throw error;
    if (appLoadAttempt < MAX_APP_LOAD_ATTEMPTS) {
      await delay(APP_LOAD_RETRY_DELAYS_MS[appLoadAttempt] || 0);
      return loadApp();
    }
    if (requestBoundedDocumentReload()) return new Promise(() => {});
    throw error;
  });
  return appPromise;
}

function importApplication(attempt) {
  return attempt === 0
    ? import("./app.js")
    : import(`./app.js?bootstrap-retry=${attempt}`);
}

function isTransientModuleFetchFailure(error) {
  return error instanceof TypeError
    && /failed to fetch dynamically imported module|error loading dynamically imported module|importing a module script failed/i.test(String(error.message || error));
}

function delay(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

function requestBoundedDocumentReload() {
  try {
    const previous = Number(window.sessionStorage.getItem(APP_RELOAD_SESSION_KEY));
    if (Number.isFinite(previous) && Date.now() - previous < APP_RELOAD_COOLDOWN_MS) return false;
    window.sessionStorage.setItem(APP_RELOAD_SESSION_KEY, String(Date.now()));
    window.location.reload();
    return true;
  } catch {
    return false;
  }
}

function clearReloadMarker() {
  try {
    window.sessionStorage.removeItem(APP_RELOAD_SESSION_KEY);
  } catch {
    // Storage may be unavailable in restricted browser contexts.
  }
}

function hasPendingReloadRecovery() {
  try {
    const previous = Number(window.sessionStorage.getItem(APP_RELOAD_SESSION_KEY));
    return Number.isFinite(previous) && Date.now() - previous < APP_RELOAD_COOLDOWN_MS;
  } catch {
    return false;
  }
}

function reportAppFailure(error) {
  const status = document.querySelector("#status");
  if (status) {
    status.textContent = "Application failed to initialize";
    status.dataset.state = "error";
  }
  setArtifactEntryPhase("unavailable", { message: "The analyzer could not load. Choose the file again to retry." });
  console.error("[bootstrap] Application failed to initialize.", error);
}

function requestApplication() {
  return loadApp().catch(reportAppFailure);
}

function requestsApplication(target) {
  if (target instanceof Element && target.closest("#modelSearchForm, #homeSearchResults")) return false;
  return target instanceof Element && Boolean(target.closest(
    "#fileInput, #artifactBundleInput, #runAudit, #trySampleModel, #dropzone, #authOpen, #copyCitationBtn, #webUsageControls, [data-sample-id], [data-target-id], [data-module]",
  ));
}

function startForInteraction(event) {
  if (requestsApplication(event.target)) requestApplication();
}

async function replayFileChange(event) {
  if (replayingFileChange || appLoaded || !["fileInput", "artifactBundleInput"].includes(event.target?.id)) return;
  if (!event.target.files?.length) return;
  event.stopImmediatePropagation();
  setArtifactEntryPhase("preparing", { file: event.target.files[0] });
  try { await loadApp(); } catch (error) { reportAppFailure(error); return; }
  replayingFileChange = true;
  event.target.dispatchEvent(new Event("change", { bubbles: true }));
  replayingFileChange = false;
}

async function replayCommand(event) {
  if (replayingInteraction || appLoaded || !requestsApplication(event.target)) return;
  if (event.target.closest("#fileInput, #artifactBundleInput, label[for='fileInput'], label[for='artifactBundleInput']")) return;
  const command = event.target.closest("button, [role='button'], [data-sample-id], [data-target-id], [data-module]");
  if (!command) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  await loadApp();
  replayingInteraction = true;
  command.click();
  replayingInteraction = false;
}

async function replayArtifactDrop(event) {
  if (!event.dataTransfer?.types.includes("Files") || replayingDrop || appLoaded || !(event.target instanceof Element) || !event.target.closest("#dropzone")) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  const target = event.target.closest("#dropzone");
  const dataTransfer = event.dataTransfer;
  setArtifactEntryPhase("preparing", { file: dataTransfer?.files?.[0] });
  try { await loadApp(); } catch (error) { reportAppFailure(error); return; }
  replayingDrop = true;
  target.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer }));
  replayingDrop = false;
}

document.addEventListener("pointerdown", startForInteraction, { capture: true, passive: true });
document.addEventListener("focusin", startForInteraction, { capture: true, passive: true });
document.addEventListener("change", replayFileChange, { capture: true });
document.addEventListener("click", replayCommand, { capture: true });
document.addEventListener("drop", replayArtifactDrop, { capture: true });

document.addEventListener("dragenter", requestApplication, { capture: true, passive: true });

// A bounded document reload resets a failed browser module map. Resume only
// that explicit recovery attempt; ordinary visits remain interaction-loaded.
if (hasPendingReloadRecovery()) requestApplication();

// Name search loads its small, local-only index without starting the analyzer.
const entrySearch = () => import("./lib/entry-discovery.js").then(module => module.mountEntryDiscovery()).catch(() => {
  const status = document.getElementById("homeSearchStatus");
  if (status) status.textContent = "Search could not load. Retry or open the model library.";
});
const modelSearchInput=document.getElementById("modelNameSearch");
modelSearchInput?.addEventListener("focus", entrySearch);
modelSearchInput?.addEventListener("input", entrySearch);
if(modelSearchInput&&(document.activeElement===modelSearchInput||modelSearchInput.value||new URL(location.href).searchParams.has('q')))entrySearch();
document.getElementById("modelSearchForm")?.addEventListener("submit", event => { event.preventDefault(); entrySearch(); });

const atlasSection=document.getElementById('atlasSection');
const entryMap=()=>import('./lib/entry-discovery.js').then(m=>m.mountEntryDiscovery().map());
if(atlasSection){const observer=new IntersectionObserver(rows=>{if(rows.some(r=>r.isIntersecting)){observer.disconnect();entryMap();}});observer.observe(atlasSection);}
if(new URLSearchParams(location.hash.slice(1)).has('atlas'))entryMap();

async function comparisonExample(id){
 try{await (await import('./lib/comparison-examples.js')).loadComparisonExample(id,loadApp);}catch(error){document.getElementById('homeSearchStatus').textContent=error.message;}
}
document.addEventListener('click',event=>{const button=event.target.closest?.('[data-comparison-example]');if(button)comparisonExample(button.dataset.comparisonExample);});
const requestedExample=new URLSearchParams(location.search).get('example');if(requestedExample)comparisonExample(requestedExample);
// Reuse the same staging and sample verification paths for the unified entry.
document.addEventListener('click',async event=>{
 const sample=event.target.closest?.('[data-entry-sample]');if(!sample)return;
 await loadApp();const select=document.getElementById('sampleModelSelect');select.value=sample.dataset.entrySample;select.dispatchEvent(new Event('change',{bubbles:true}));document.getElementById('trySampleModel').click();
});
for(const name of ['dragover','drop'])document.addEventListener(name,async event=>{
 if(!event.dataTransfer?.types.includes('Files')||event.target.closest?.('#dropzone'))return;
 event.preventDefault();if(name!=='drop'||document.body.dataset.workflowState==='running')return;
 const dataTransfer=event.dataTransfer;setArtifactEntryPhase('preparing',{file:dataTransfer.files?.[0]});try{await loadApp();}catch(error){reportAppFailure(error);return;}document.getElementById('dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer}));
});

// Optional agent bridge: keep the first screen and unsupported browsers lightweight.
document.getElementById('webMcpEnabled')?.addEventListener('change', async () => {
  try {
    const { mountWebMcp } = await import('./lib/webmcp.js');
    mountWebMcp(async () => (await loadApp()).browserAgentWorkspace);
  } catch {
    document.getElementById('webMcpEnabled').checked = false;
    document.getElementById('webMcpStatus').textContent = 'Browser tools could not load. Use the page controls.';
  }
});
