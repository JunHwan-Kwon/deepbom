import {compositionSegments,modelPresentation,modelFormat} from '../web/lib/model-presentation.js';
const count=n=>n.toLocaleString('en-US');
export function compositionHtml(view,e){
 const parts=compositionSegments(view);
 const caption=view.caption+': '+parts.map(p=>`${p.label} ${p.count} of ${view.total}`).join(', ');
 const bar=parts.map(p=>`<span ${p.attribute}="${e(p.tone)}" style="width:${p.percent}%" title="${e(p.label)}: ${count(p.count)} of ${count(view.total)} (${p.percent.toFixed(1)}%)"></span>`).join('');
 const legend=parts.map(p=>`<span title="${e(p.family)}"><i ${p.attribute}="${e(p.tone)}" aria-hidden="true"></i>${e(p.label)} ×${count(p.count)}</span>`).join('');
 return `<div class="entry-operator-glyph" role="img" aria-label="${e(caption)}">${bar}</div><p class="entry-operator-legend">${legend}</p>`;
}
export function neighborTasks(row){
 const tasks=modelPresentation(row).tasks;
 return tasks.length?tasks.map(t=>`${t.basis==='inferred'?'Inferred':'Declared'}: ${t.declared_task||t.task}`).join(' · '):'Task not recorded';
}
export function modelDescription(row){
 const view=modelPresentation(row);
 if(!view.indexable)return `Recorded metadata for ${row.title}. Detailed tensor inventory is not available.`;
 const types=view.dtypes||row.facts?.dtypes||[];
 const items=[`${modelFormat(row.format)} ${types.join(' / ')} artifact evidence for ${row.title}${row.variant?' ('+row.variant+')':''}`.replace(/\s+/g,' ')];
 if(row.inspection)items.push(`Records ${row.inspection.counts.high} high-priority findings to review`);
 else if(row.insights?.ranges.length)items.push('Includes recorded output quantization ranges');
 else items.push(`Records ${count(row.facts.tensor_count)} tensors`);
 items.push(row.bom?'Includes file scope, source identity and a downloadable CycloneDX BOM':'Includes file scope, source identity and inspection details');
 return items.join('. ')+'.';
}
export function evidenceSections(row,{e,link,section}){
 const groups=row.insights?.ranges||[];
 const rendered=groups.map(g=>{
  const c=g.counts,summary=[c.zero?`${c.zero} zero-based`:null,c.signed?`${c.signed} spanning negative and positive values`:null,c.other?`${c.other} other`:null].filter(Boolean).join(' · ');
  const distinct=new Map();for(const r of g.ranges){const key=JSON.stringify([r.lower,r.upper]);if(!distinct.has(key))distinct.set(key,{range:r.value,operators:[]});distinct.get(key).operators.push(r.operator);}
  const common=[...distinct.values()].sort((a,b)=>b.operators.length-a.operators.length)[0];
  return `<li><strong>${e(g.op)}</strong><p>${count(g.ranges.length)} recorded output ${g.ranges.length===1?'range':'ranges'}: ${e(summary)}.${common.operators.length>1?` Most frequent: ${e(common.range)} (${common.operators.length} outputs).`:""}${c.missing?` ${c.missing} ${c.missing===1?'operator has':'operators have'} no supported per-tensor output range in this profile.`:''}</p><details><summary>View ${distinct.size} distinct ${distinct.size===1?'range':'ranges'} and operator positions</summary><ul>${[...distinct.values()].map(r=>`<li>${e(r.range)} · ${r.operators.length} ${r.operators.length===1?'output':'outputs'} <small>(operators ${e(r.operators.join(', '))})</small></li>`).join('')}</ul></details></li>`;
 });
 const rangeHtml=groups.length?section('Output quantization ranges',`<p>Derived from stored scales, zero-points and integer code limits. These are representable output ranges; they do not by themselves establish an activation function or measured clipping.</p><ul class="model-range-summary">${rendered.slice(0,2).join('')}</ul>${groups.length>2?`<details><summary>View ${groups.length-2} more operator types</summary><ul class="model-range-summary">${rendered.slice(2).join('')}</ul></details>`:''}<p>${link('Inspect the recorded graph',row.structure)}</p>`):'';
 const inspection=row.inspection;
 if(!inspection)return rangeHtml+section('Findings and deployment evidence',`<p>Finding counts and runtime placement are not recorded in this ${row.insights?'graph profile':'inventory'}. Missing results are not zero findings or confirmed device support.</p><p>${link('Inspect your copy for findings and deployment assumptions','/?inspect='+encodeURIComponent(row.id)+'#artifactEntry')} ${row.structure?'· '+link('Open the recorded structure',row.structure):''}</p>`);
 const c=inspection.counts,priority=inspection.findings.filter(f=>['high','critical'].includes(f.severity));
 const deployment=inspection.findings.filter(f=>f.evidence_class==='PREDICTED'&&f.id.startsWith('EA-DEL-'));
 const summary=section('Recorded inspection findings',`<p class="model-review-headline"><strong>${c.high} high-priority findings to review</strong> · ${c.defects} artifact defects observed</p><p>${c.cautions} cautions · ${c.gaps} evidence gaps. Counts refer to this saved inspection and its supplied inputs.</p><details><summary>View ${priority.length} high-priority findings</summary><ul>${priority.map(f=>`<li><strong>${e(f.title)}</strong> <small>${e(f.finding_kind.replaceAll('_',' '))}</small></li>`).join('')}</ul></details><details><summary>Read all ${inspection.findings.length} findings and their evidence</summary>${inspection.findings.map(f=>`<article><h3>${e(f.title)}</h3><p>${e(f.severity)} · ${e(f.evidence_class)} · ${e(f.finding_kind.replaceAll('_',' '))}</p><p>${e(f.summary)}</p><p>${e(f.interpretation)}</p><p>${e(f.recommendation)}</p></article>`).join('')}</details><p>${link('Download the complete inspection JSON',inspection.href)}</p><details><summary>Inspection provenance</summary><p>Analyzer ${e(inspection.version)} · build <code>${e(inspection.build)}</code></p><p>Rulepack SHA-256: <code>${e(inspection.rulepack)}</code></p><p>Receipt file SHA-256: <code>${e(inspection.sha256)}</code></p></details>`);
 const placement=section('Deployment review',deployment.length?deployment.map(f=>`<p><strong>Predicted · ${e(f.title)}</strong></p><p>${e(f.recommendation)}</p><details><summary>View predicted edges and assumptions</summary><p>${e(f.summary)}</p><p>${e(f.interpretation)}</p></details>`).join('')+'<p>Static XNNPACK assignment under the saved inspection’s assumptions. Build support and actual runtime placement require separate evidence; this is not a device measurement.</p>':'<p>No deployment-placement prediction is recorded in this receipt.</p>');
 return rangeHtml+summary+placement;
}
