// Presentation of existing Artifact IR, ordered correspondence and numeric receipts.
// Never interpret a conversion mismatch as a count of changed weights.
import {getArtifactIrContext} from './artifact-ir-context.js';
import {buildSemanticArtifactDiff} from './semantic-artifact-diff.js';
import {evaluateChangePolicy} from './change-policy.js';
import {orderedGraphDiff} from './model-ordered-diff.js';
import {graphFromAnalysis} from './model-search-graph.js';
import {canonicalJson} from './report-utils.js';
import {trainingNameHints} from './comparison-procedures.js';

export function comparisonChanges({baselineAnalysis:a,candidateAnalysis:b,baselineBytes,candidateBytes,receipt}) {
 const ir=(analysis,identity)=>getArtifactIrContext(analysis,identity)?.artifact_ir;
 const left=ir(a,receipt.baseline),right=ir(b,receipt.candidate);
 if(!left||!right)throw Error('Comparison summary requires both bound Artifact IR documents.');
 const diff=a.format===b.format?buildSemanticArtifactDiff(left,right):null;
 const ordered=orderedGraphDiff(graphFromAnalysis(a),graphFromAnalysis(b));
 const interfaces=diff?.graph_delta.interface_comparison_status==='assessed_serialized_contracts'
  ?diff.graph_delta.input_contract_changed||diff.graph_delta.output_contract_changed?'changed':'unchanged':'not_assessed';
 const counts=Object.fromEntries(['same','precision','activation','structure','unpaired'].map(k=>[k,ordered.rows?.filter(r=>r.change_category===k).length||0]));
 const metrics=receipt.tensors.map(r=>r.numerical_representation==='incomparable_units_without_affine_contract'||['quantized_baseline_contract_changed','conversion_requires_a_separate_numeric_contract'].includes(r.reason)?null:r.numerical_similarity),weights={total:metrics.length,changed:metrics.filter(r=>r?.observed==='changed_values').length,equal:metrics.filter(r=>r?.observed==='equal_values').length};
 weights.unassessed=weights.total-weights.changed-weights.equal;
 const types=x=>[...new Set((x.tensors||[]).map(t=>t.dtype))].sort();
 const precision=receipt.tensors.some(r=>r.baseline_dtype&&r.candidate_dtype&&r.baseline_dtype!==r.candidate_dtype)||canonicalJson(types(a))!==canonicalJson(types(b));
 const policies={};
 for(const profile of ['weights_only','preserve_interface_and_structure'])policies[profile]=diff?evaluateChangePolicy(diff,{schema:'deepbom.change_policy.v1',profile,mode:'enforce'},{baselineBytes,candidateBytes,baselineAnalysis:a,candidateAnalysis:b}):null;
 const badges=[];
 if(a.format!==b.format)badges.push('Format change');
 if(interfaces==='changed')badges.push('Interface change');
 if(ordered.status==='assessed'&&(counts.structure||counts.unpaired))badges.push('Structural differences');
 if(counts.activation)badges.push('Activation-field change');
 if(precision)badges.push('Precision change');
 if(weights.changed)badges.push(policies.weights_only?.decision==='pass'?'Weights only':'Weight values changed');
 const metadataKeys=['metadata_properties','producer_name','producer_version','model_domain','model_version','model_doc_string','graph_doc_string'];
 const metadata=a.format===b.format&&a.metadata_presence&&b.metadata_presence?metadataKeys.filter(k=>canonicalJson(a.metadata_presence[k]??null)!==canonicalJson(b.metadata_presence[k]??null)):null;
 if(metadata?.length)badges.push('Metadata change');
 return {baseline_sha256:receipt.baseline.sha256,candidate_sha256:receipt.candidate.sha256,interfaces,
  structure:ordered.status==='assessed'?{status:'assessed',...ordered.coverage,categories:counts,boundary:ordered.boundary}:{status:'not_assessed',reason:ordered.reason},weights,badges,policies,metadata,name_hints:trainingNameHints(b),
  semantic_diff:diff,scope:'Weight counts refer to fully observed paired decoded values (dequantized where supported), not conversion verdicts. Graph alignment proposes locations, not execution equivalence. Unknown evidence never establishes unchanged behavior.'};
}
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export function changeSummaryMarkup(summary,profile='any'){
 if(!summary)return '';
 const s=summary.structure,w=summary.weights,p=summary.policies[profile],label=profile==='weights_only'?'Weights only':'Preserve interface and structure';
 return `<section class="change-summary" aria-label="What changed"><h3 tabindex="-1">What changed between these files?</h3><p class="change-badges">${summary.badges.map(b=>`<span>${esc(b)}</span>`).join(' ')||'No classified change in the assessed scope'}</p><dl><dt>Interfaces</dt><dd>${summary.interfaces==='not_assessed'?'Not assessed across these files; an exact interface check requires two supported same-format serialized graphs.':esc(summary.interfaces)+ ' serialized contracts'}</dd><dt>Structure</dt><dd>${s.status==='assessed'?`${s.paired} operators aligned · ${s.categories.precision} precision-only · ${s.categories.activation} activation-field · ${s.categories.structure} other field changes · ${s.query_only} reference-only · ${s.candidate_only} candidate-only` : esc(s.reason)}</dd><dt>Weights</dt><dd>${w.changed} of ${w.total} candidate records have changed decoded values · ${w.equal} equal · ${w.unassessed} not fully assessed</dd><dt>Metadata</dt><dd>${summary.metadata===null?'No comparable declared-metadata projection.':summary.metadata.length?'Changed recorded fields: '+summary.metadata.map(esc).join(', '):'No difference in compared publisher / model metadata fields.'}</dd></dl><p class="note">${esc(summary.scope)}</p>${summary.name_hints?.fake_quant||summary.name_hints?.fold?`<p>Name hints: ${summary.name_hints.fake_quant} FakeQuant; ${summary.name_hints.fold} Fold. Check the producer’s QAT / folding records; these names do not establish how the file was created.</p>`:''}<div class="change-scope-result" role="status"><strong>Allowed change: ${profile==='any'?'Any — no gate requested':esc(label)+' — '+(p?esc(p.decision.toUpperCase()):'PENDING')}</strong>${profile==='any'?'<p>No allowed-change approval is implied.</p>':p?`<ul>${p.checks.map(c=>`<li>${esc(c.name.replaceAll('_',' '))}: ${esc(c.status)} — ${esc(c.reason)}</li>`).join('')}</ul><p class="note">${esc(p.interpretation_boundary)}</p>`:'<p>The shared change-scope gate requires matching artifact formats. Cross-format scope remains pending.</p>'}</div></section>`;
}
