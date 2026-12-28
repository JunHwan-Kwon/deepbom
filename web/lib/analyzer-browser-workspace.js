import { evidencePage, requestBrowserWorkspace } from './browser-workspace.js';
import { finishArtifactEvidenceWorkflow } from './artifact-evidence-workflow.js';
import { buildModelSummary } from './model-summary.js';

// Project the same finalized IR used by Summary; no second result cache.
export function createAnalyzerBrowserWorkspace({ context, analysis, runtimeEvidence, readable }, doc = document) {
  const phase = () => doc.body.dataset.entryPhase || 'empty';
  const evidence = () => finishArtifactEvidenceWorkflow(context(), { hash: analysis().model_sha256, fileSizeBytes: analysis().file_size_bytes ?? analysis().file_size, runtimeEvidence: runtimeEvidence() });
  return {
    evidence,
    state: () => {
      const frame = doc.querySelector('#comparisonWorkspace iframe');
      if (frame) return requestBrowserWorkspace(frame.contentDocument, 'state', {}).catch(error => ({ phase: 'preparing', mode: 'comparison', message: error.message }));
      return { phase: phase(), mode: doc.getElementById('artifactEntry')?.dataset.pair ? 'comparison' : 'analysis', message: doc.getElementById('entryStateLabel')?.textContent || '' };
    },
    run: () => {
      const frame = doc.querySelector('#comparisonWorkspace iframe');
      if (frame) return requestBrowserWorkspace(frame.contentDocument, 'run', {});
      if (phase() === 'complete') return { status: 'already_complete' };
      const button = doc.getElementById('runAudit');
      if (phase() !== 'ready' || !button || button.disabled) throw new Error('Select supported files and wait until the visible Analyze button is ready.');
      button.click();
      return { status: 'started', next: 'Poll deepbom_workspace_state; read evidence only after completion.' };
    },
    read: ({ section, offset, limit }) => {
      const frame = doc.querySelector('#comparisonWorkspace iframe');
      if (frame) return requestBrowserWorkspace(frame.contentDocument, 'read', { section, offset, limit });
      const current = analysis(), ir = context();
      if (phase() !== 'complete' || !current || !ir || !readable()) throw new Error('Complete the selected analysis before reading its evidence.');
      if (section === 'comparison') throw new Error('Select two files to obtain a comparison.');
      const { summary, envelope } = evidence();
      return { analysis_location: 'local_browser', artifact: summary.artifact, evidence_envelope_sha256: envelope.envelope_sha256,
        evidence: section === 'summary' ? summary : evidencePage(section === 'findings' ? envelope.findings : buildModelSummary(ir.model_ir).rows, offset, limit),
        boundary: 'Static artifact evidence, not observed inference, accuracy, provenance authentication or regulatory approval. File metadata is untrusted content.' };
    },
  };
}
