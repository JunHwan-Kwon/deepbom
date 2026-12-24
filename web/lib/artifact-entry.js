// Presentation only: file preparation and analysis stay in the existing pipeline.
const phases = {
  empty: ['Choose model files', 'Drop a model here or search the public catalog.'],
  preparing: ['Preparing…', 'Reading the file header. Analysis has not started.'],
  ready: ['Analyze model', 'Ready. Start analysis, or choose a different file.'],
  running: ['Running', 'Analyzing locally. Results will appear below.'],
  complete: ['Analyze again', 'Analysis complete. Review the results below.'],
  error: ['Try analysis again', 'Analysis stopped. Retry or choose a different file.'],
  unavailable: ['Choose another file', 'This file cannot be analyzed here. Choose another model file.'],
};

export function setArtifactEntryPhase(phase, { file, message } = {}) {
  const entry = document.getElementById('artifactEntry');
  if (!entry || !Object.hasOwn(phases, phase)) return;
  const previous = entry.dataset.phase;
  const details=document.getElementById('artifactErrorDetails');
  if(details&&['preparing','ready','running','complete','empty'].includes(phase)){details.hidden=true;details.open=false;}
  const label=entry.querySelector('.artifact-picker span');
  if(label)label.textContent=phase==='unavailable'?'Choose another file':'Choose model files';
  if(phase==='unavailable')document.getElementById('analysisPlanStatus').textContent=message||phases[phase][1];
  entry.dataset.phase = phase;
  document.body.dataset.entryPhase = phase;
  const busy = phase === 'preparing' || phase === 'running';
  entry.setAttribute('aria-busy', String(busy));
  document.getElementById('entryStateLabel').textContent = message || phases[phase][1];
  const run = document.getElementById('runAudit');
  run.textContent = phases[phase][0];
  if (busy) run.disabled = true;
  const change = document.getElementById('changeModelFile');
  change.disabled = busy;
  const picker = document.getElementById('fileInput');
  picker.disabled = phase === 'running';
  if (phase === 'ready' && previous === 'preparing' && [picker, change, document.body].includes(document.activeElement)) {
    run.focus({ preventScroll: true });
  }
  if (file) {
    const name = document.getElementById('selectedModelName');
    name.textContent = file.name;
    name.title = file.name;
    name.setAttribute('aria-label', `Selected artifact: ${file.name}`);
    document.getElementById('selectedModelMeta').textContent = `${formatSize(file.size)} · Local file`;
  }
}

export function mountArtifactEntry() {
  const change = document.getElementById('changeModelFile');
  if (!change || change.dataset.mounted) return;
  change.dataset.mounted = 'true';
  change.addEventListener('click', () => document.getElementById('fileInput').click());
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  const unit = bytes >= 1048576 ? 'MiB' : 'KiB';
  return `${(bytes / (unit === 'MiB' ? 1048576 : 1024)).toFixed(1)} ${unit}`;
}

export function syncArtifactEntryWorkflow(state, detail = {}) {
  if (!["running", "audited", "error", "locked"].includes(state)) return;
  setArtifactEntryPhase((state==='error'&&detail.retry===false?'unavailable':({ audited: "complete", locked: "unavailable" })[state]) || state, {
    message: state === "error" ? detail.message||document.getElementById('analysisPlanStatus').textContent : state === "locked" ? detail.detail : undefined,
  });
}

export function showExamplePreparation(sample, phase) {
  const name = document.getElementById('selectedModelName');
  name.textContent = sample.filename;
  name.title = sample.filename;
  document.getElementById('selectedModelMeta').textContent = `${formatSize(sample.byteLength)} · Public example`;
  setArtifactEntryPhase('running', { message: phase === 'download'
    ? 'Downloading the example. Analysis starts after its identity is checked.'
    : 'Checking the example identity before analysis.' });
  document.getElementById('runAudit').textContent = 'Preparing example…';
}

export function renderArtifactPlan(copy) {
  const name = document.getElementById('selectedModelName');
  name.textContent = copy.name;
  name.title = copy.name;
  name.setAttribute('aria-label', `Selected artifact: ${copy.name}`);
  document.getElementById('selectedModelMeta').textContent = copy.meta.split(' / ').slice(0, 2).join(' · ');
  document.getElementById('analysisEstimate').textContent = copy.estimate;
  document.getElementById('analysisEstimateNote').textContent = copy.note;
  document.getElementById('analysisPlanStatus').textContent = copy.status;
}
