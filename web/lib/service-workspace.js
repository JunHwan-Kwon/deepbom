import {setArtifactEntryPhase} from './artifact-entry.js';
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
    const details = doc.createElement('details'); if(id)details.id = id; details.className = 'workspace-disclosure';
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

let closeComparisonTransfer=()=>{};
export function openLocalWeightComparison(file,{publicModelId=null,referenceFile=null}={}) {
 if(!(file instanceof File)){openArtifactInput();return;}
 const entry=document.getElementById('artifactEntry'),root=document.createElement('section'),message=document.createElement('p'),frame=document.createElement('iframe'),nonce=crypto.randomUUID();
 if(entry.dataset.phase==='running')return;closeComparisonTransfer();
 root.id='comparisonWorkspace';root.className='comparison-workspace';root.setAttribute('aria-label','Model comparison');
 message.setAttribute('role','status');message.textContent='Preparing comparison…';frame.title='Model comparison';
 frame.src='/search/?mode=compare&embed=workspace#'+new URLSearchParams({transfer:nonce,...(publicModelId?{public:publicModelId}:{})});
 root.append(message,frame);document.getElementById('artifactInputDisclosure').after(root);
 let sizeObserver,themeObserver,busyObserver,timer;
 const cleanup=()=>{clearTimeout(timer);window.removeEventListener('message',receive);entry.removeEventListener('artifact-file',cleanup);sizeObserver?.disconnect();themeObserver?.disconnect();busyObserver?.disconnect();root.remove();closeComparisonTransfer=()=>{};};
 const receive=event=>{
  if(event.origin!==location.origin||event.source!==frame.contentWindow||event.data?.nonce!==nonce)return;
  if(event.data.type==='deepbom-comparison-ready')frame.contentWindow.postMessage({type:'deepbom-comparison-file',nonce,file,...(referenceFile instanceof File?{referenceFile}:{})},location.origin);
  if(event.data.type==='deepbom-comparison-received'){clearTimeout(timer);message.hidden=true;root.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});}
 };
 const failed=()=>{message.hidden=false;message.textContent='Comparison could not load. Select Analyze again to retry.';};
 frame.onload=()=>{
  const child=frame.contentDocument;if(!child?.getElementById('lineage')){failed();return;}
  child.documentElement.dataset.embedded='workspace';
  child.documentElement.dataset.paired=String(referenceFile instanceof File);
  if(referenceFile){const panel=child.getElementById('lineage'),status=child.getElementById('lineageStatus');let started=false;busyObserver=new MutationObserver(()=>{const busy=panel.getAttribute('aria-busy')==='true';if(busy)started=true;if(started){setArtifactEntryPhase(busy?'running':status.dataset.error==='true'?'error':'complete',{message:status.textContent});document.getElementById('runAudit').disabled=busy;}});busyObserver.observe(panel,{attributes:true,attributeFilter:['aria-busy']});}
  const sync=()=>{child.documentElement.dataset.theme=document.documentElement.dataset.theme||'';};sync();themeObserver=new MutationObserver(sync);themeObserver.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
  const main=child.querySelector('main');
  sizeObserver=new ResizeObserver(()=>requestAnimationFrame(()=>{frame.style.height=Math.ceil(main.getBoundingClientRect().height)+32+'px';}));sizeObserver.observe(main);
 };
 timer=setTimeout(failed,60000);
 window.addEventListener('message',receive);entry.addEventListener('artifact-file',cleanup);closeComparisonTransfer=cleanup;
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
  doc.getElementById('fileInput')?.focus({preventScroll: true});
}
