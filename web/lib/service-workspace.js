import {buildModelAtGlance} from './model-glance.js';
import {renderExplorerQuestionEntry} from './explorer-question-view.js';
import {renderExecutionPlacementProgress} from './execution-placement-view.js';

// Move existing controls, retaining their IDs, listeners and evidence contracts.
export function prepareServiceWorkspace(doc = document) {
  const $ = id => doc.getElementById(id);
  const fold = (id, label, nodes, before) => {
    const details = doc.createElement('details'); details.id = id; details.className = 'workspace-disclosure';
    const summary = doc.createElement('summary'); summary.textContent = label; details.append(summary);
    before.before(details); nodes.filter(Boolean).forEach(node => details.append(node)); return details;
  };
  const input = fold('artifactInputDisclosure', 'Replace model or add evidence', [$('dropzone')], $('dropzone'));
  input.open = true;
  input.after($('workflowConsole'));
  fold('targetDeviceDisclosure', 'Change target device or accelerator', [$('targetSwitcherBar'), $('acceleratorSwitcherBar')], $('reviewSummaryPanel'));
  fold('evidenceContextDisclosure', 'Analysis scope, runtime evidence and usage preferences',
    [$('formatCapabilityPanel'), $('auditClaimBoundary'), $('webUsageControls')].filter(Boolean), $('artifactDossier'));
  fold('artifactIdentityDisclosure', 'Artifact identity and file evidence', [$('artifactDossier')], $('artifactDossier'));
  const palette = $('analysisPalette');
  fold('advancedToolsDisclosure', 'Additional analysis tools', [palette], palette);
  // Keep the top-level workspace navigation independent from the input panel.
  $('workflowConsole').prepend($('workflowRail'));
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
  const picker = doc.querySelector('.artifact-picker');
  doc.querySelector('.artifact-drop-target')?.replaceWith(picker);
}

export function renderSummaryDecisions(root, analysis, runtimeEvidence, onOpen) {
  if (!root || !analysis) return;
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
export function openLocalWeightComparison(file) {
  if (!(file instanceof File)) { window.open('/search/#lineage', '_blank', 'noopener'); return; }
  const nonce = crypto.randomUUID();
  const child = window.open(`/search/#transfer=${nonce}`, '_blank');
  if (!child) return;
  const finish = () => { window.removeEventListener('message', receive); clearTimeout(timer); };
  const receive = event => {
    if (event.origin !== location.origin || event.source !== child || event.data?.type !== 'deepbom-comparison-ready' || event.data.nonce !== nonce) return;
    child.postMessage({type: 'deepbom-comparison-file', nonce, file}, location.origin); finish();
  };
  const timer = setTimeout(finish, 60000);
  window.addEventListener('message', receive);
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
