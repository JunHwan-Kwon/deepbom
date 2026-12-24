import {mountPairedFileEntry} from './paired-file-entry.js';
import {buildModelAtGlance} from './model-glance.js';
import {renderExplorerQuestionEntry} from './explorer-question-view.js';
import {renderExecutionPlacementProgress} from './execution-placement-view.js';

// Move existing controls, retaining their IDs, listeners and evidence contracts.
export function prepareServiceWorkspace(doc = document, comparisonFile=()=>null, preparePair=()=>{}) {
  doc.defaultView?.addEventListener('deepbom:compare-public',event=>{
    const file=selectedPair?.()||comparisonFile();if(file instanceof File&&typeof event.detail?.id==='string'){event.preventDefault();openLocalWeightComparison(file,{publicModelId:event.detail.id});}
  });
  const $ = id => doc.getElementById(id);
  const fold = (id, label, nodes, before) => {
    const details = doc.createElement('details'); details.id = id; details.className = 'workspace-disclosure';
    const summary = doc.createElement('summary'); summary.textContent = label; details.append(summary);
    before.before(details); nodes.filter(Boolean).forEach(node => details.append(node)); return details;
  };
  const input = fold('artifactInputDisclosure', 'Replace model or add evidence', [$('dropzone')], $('dropzone'));
  input.open = true;
  input.after($('workflowConsole'));
  const target = fold('targetDeviceDisclosure', 'Change CPU cost profile or accelerator', [$('targetSwitcherBar'), $('acceleratorSwitcherBar')], $('reviewSummaryPanel'));
  const targetNote = doc.createElement('p'); targetNote.textContent = 'The CPU cost profile is a saved analysis assumption shared by ONNX and TFLite. It does not identify your device. Choose a profile that matches the intended deployment.';
  target.querySelector('summary').after(targetNote);
  fold('evidenceContextDisclosure', 'Analysis scope, runtime evidence and usage preferences',
    [$('formatCapabilityPanel'), $('auditClaimBoundary'), $('webUsageControls')].filter(Boolean), $('artifactDossier'));
  fold('artifactIdentityDisclosure', 'Artifact identity and file evidence', [$('artifactDossier')], $('artifactDossier'));
  const palette = $('analysisPalette');
  fold('advancedToolsDisclosure', 'Additional analysis tools', [palette], palette);
  // Keep the top-level workspace navigation independent from the input panel.
  $('workflowConsole').prepend($('workflowRail'));
  for (const id of ['summary','insightDashboard','perfVisuals','tables','diagramSection','findingsPanel','graphExplorer','metadataWorkspace','weightWorkspace','redesignPanel','inferencePanel']) {
    const panel = $(id);
    if (panel && !$('workflowConsole').contains(panel)) $('workflowConsole').append(panel);
  }
  const glance = $('modelGlancePanel');
  const glanceDetails = fold('deploymentDecisionDetails', 'Detailed target model, cost components and top operations', [glance], glance);
  glanceDetails.classList.add('panel-disclosure');
  for (const panel of doc.querySelectorAll('.perf-visual-grid > .perf-panel')) {
    const title = panel.querySelector('h3')?.textContent || ({llmEvidencePanel: 'Architecture and language-model evidence', executionPlacementPanel: 'Execution placement and runtime evidence'})[panel.id] || 'Additional evidence';
    const details = fold('', title, [panel], panel);
    details.classList.add('panel-disclosure');
    if (panel.classList.contains('wide')) details.classList.add('wide');
  }
  for (const node of doc.querySelectorAll('#insightDashboard > .insight-layout, #insightDashboard > .professional-panels')) {
    const details = fold('', node.classList.contains('insight-layout') ? 'Static metrics and triage signals' : 'Follow-up, roofline and fallback details', [node], node);
    details.classList.add('panel-disclosure');
  }
  compactViewChoice(doc, 'analysisTopic', 'Deployment topic', [...doc.querySelectorAll('[data-audit-tab]')], 'auditTab', '.audit-tabs');
  compactViewChoice(doc, 'graphViewChoice', 'Graph view', [...doc.querySelectorAll('[data-explorer-tab]')], 'explorerTab', '.explorer-tab-bar');
  const selectedPair=mountPairedFileEntry(openLocalWeightComparison,doc,preparePair);
  const picker = doc.querySelector('.artifact-picker');
  doc.querySelector('.artifact-drop-target')?.replaceWith(picker);
}

export function renderSummaryDecisions(root, analysis, runtimeEvidence, onOpen) {
  if (!root || !analysis) return;
  const generation = Symbol(); root.discoveryGeneration = generation;
  import('./workspace-discovery.js').then(({mountWorkspaceDiscovery}) => {
    if (root.isConnected && root.discoveryGeneration === generation) mountWorkspaceDiscovery(root, analysis);
  }).catch(error => console.error('Public structure comparison unavailable', error));
  const cards = renderExplorerQuestionEntry({analysis, glance: buildModelAtGlance(analysis), runtimeEvidence, onOpen});
  cards.id = 'summaryDecisions';
  const heading = document.createElement('h3'); heading.textContent = 'Target at a glance';
  cards.querySelector('header').replaceChildren(heading);
  const actions = root.querySelector('.review-summary-actions');
  actions?.before(cards);
  const progress = renderExecutionPlacementProgress(analysis, runtimeEvidence?.runtimeAssignmentEvidence);
  progress.id = 'summaryPlacementProgress';
  actions?.after(progress);
}

// Transfer only between the two same-origin windows, in memory. No storage or
// server request contains the file, filename, digest or analysis.
let closeComparisonTransfer = () => {};
export function openLocalWeightComparison(file, {publicModelId=null,referenceFile=null}={}) {
  closeComparisonTransfer();
  const trigger = document.activeElement;
  document.getElementById('comparisonTransferNotice')?.remove();
  const notice = document.createElement('div'); notice.id = 'comparisonTransferNotice'; notice.className = 'comparison-transfer-notice';
  const message = document.createElement('p'); message.setAttribute('role','status');
  const help = document.createElement('p'); help.textContent = referenceFile?'Both files will be inspected and compared under the applicable procedures. No model code is executed.':publicModelId?'Compare your local file with the selected public structure. Weight arithmetic is a separate step using a complete reference file.':'Choose the original reference model (usually FP32), then select the conversion hypothesis to compare supported weights. Files stay in this browser.';
  const retry = document.createElement('button'); retry.type = 'button'; retry.textContent = 'Retry opening comparison'; retry.hidden = true;
  retry.onclick = () => openLocalWeightComparison(file,{publicModelId,referenceFile});
  const fallback = document.createElement('a'); fallback.href = publicModelId?'/search/#atlas='+encodeURIComponent(publicModelId):'/search/?mode=compare#lineage'; fallback.textContent = publicModelId?'Open Search in this tab and select your file':'Open in this tab and select both files'; fallback.hidden = true;
  notice.append(message, help, retry, fallback);
  const container = trigger?.closest('.review-summary-actions, .finding-evidence-actions');
  const atlasPanel=trigger?.closest('.atlas-panel,#artifactEntry');
  if(atlasPanel)atlasPanel.append(notice);else if (container) container.after(notice); else document.getElementById('reviewSummaryPanel')?.append(notice);
  const failed = text => { message.textContent = text; notice.dataset.state = 'error'; retry.hidden = false; fallback.hidden = false; };
  const hasFile = file instanceof File, nonce = crypto.randomUUID();
  message.textContent = hasFile ? `Opening comparison for ${file.name}…` : 'Opening the model comparison. Select your reference and candidate files there.';
  let child;
  try { child = window.open(hasFile ? `/search/?mode=compare#${new URLSearchParams({transfer:nonce,...(publicModelId?{public:publicModelId}:{})})}` : '/search/?mode=compare#lineage', '_blank'); }
  catch { failed('The comparison window could not open. Retry or continue in this tab.'); return; }
  if (!child) { failed('Your browser blocked the comparison window. Allow pop-ups for this site, retry, or continue in this tab.'); return; }
  if (!hasFile) { child.opener = null; message.textContent = 'Comparison opened. Select a reference and candidate model in the new tab.'; return; }
  message.textContent = `Sending ${file.name} to the comparison tab locally…`;
  let timer;
  const finish = () => { window.removeEventListener('message', receive); clearTimeout(timer); };
  const receive = event => {
    if (event.origin !== location.origin || event.source !== child || event.data?.nonce !== nonce) return;
    if (event.data.type === 'deepbom-comparison-ready') child.postMessage({type:'deepbom-comparison-file',nonce,file,...(referenceFile instanceof File?{referenceFile}:{})}, location.origin);
    else if (event.data.type === 'deepbom-comparison-received') {
      finish(); notice.dataset.state = 'ready'; message.textContent = referenceFile?'Both files received. Analysis and comparison are starting in the comparison tab.':publicModelId?'File received. Opening the selected public structure for comparison.':'Candidate received. Choose your reference model in the comparison tab.';
      fallback.hidden = true; retry.hidden = true;
    }
  };
  timer = setTimeout(() => { finish(); failed('The comparison tab did not confirm receipt. Retry or select the files directly.'); }, 60000);
  window.addEventListener('message', receive); closeComparisonTransfer = finish;
}

function compactViewChoice(doc, id, text, buttons, key, containerSelector) {
  if (!buttons.length) return;
  const label = doc.createElement('label'); label.className = 'workspace-topic'; label.textContent = text;
  const select = doc.createElement('select'); select.id = id;
  for (const button of buttons) {
    const option = doc.createElement('option'); option.value = button.dataset[key];
    option.textContent = (button.querySelector('strong') || button).textContent.trim().replace(/\s+/g, ' ');
    select.append(option);
    button.closest(containerSelector).hidden = true;
  }
  const sync = () => {
    buttons.forEach((button, index) => {
      select.options[index].disabled = button.disabled || button.hidden || button.dataset.formatApplicable === 'false';
      if (button.classList.contains('active')) select.value = button.dataset[key];
    });
  };
  select.addEventListener('change', () => buttons.find(button => button.dataset[key] === select.value)?.click());
  label.append(select); buttons[0].closest(containerSelector).before(label);
  const observer = new MutationObserver(sync);
  buttons.forEach(button => observer.observe(button, {attributes:true, attributeFilter:['class','disabled','hidden','data-format-applicable']}));
  sync();
}

export function openArtifactInput(doc = document) {
  const input = doc.getElementById('artifactInputDisclosure');
  if (!input) return;
  input.open = true;
  input.scrollIntoView({behavior: 'smooth', block: 'start'});
  doc.getElementById('changeModelFile')?.focus({preventScroll: true});
}
