// Build-time projections from hash-bound public evidence. No model execution.
import {readFile} from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {graphObservations,summarizeOutputRanges} from '../web/lib/search-graph-observations.js';
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const publicRoot='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/';
export async function publishedInspections(root){
 const catalog=JSON.parse(await readFile(path.join(root,'config/model-page-inspections.v1.json'))),inspections=new Map();
 if(catalog.schema!=='deepbom.model_page_inspections.v1'||!Array.isArray(catalog.inspections))throw Error('Invalid inspection catalog');
 const read=async source=>{
  if(!/^(reference|evidence)\/[a-zA-Z0-9_./-]+[.]json$/.test(source.path)||source.path.split('/').includes('..'))throw Error('Invalid inspection path');
  const bytes=await readFile(path.join(root,source.path));
  if(sha(bytes)!==source.sha256)throw Error('Inspection digest mismatch: '+source.path);
  return JSON.parse(bytes);
 };
 for(const source of catalog.inspections){
  const envelope=await read(source.receipt),bom=await read(source.bom),hash=envelope.identity?.sha256;
  if(envelope.schema!=='deepbom.artifact_evidence_envelope.v1'||!/^[a-f0-9]{64}$/.test(hash||'')||!bom.metadata?.component?.hashes?.some(h=>h.alg==='SHA-256'&&h.content===hash))throw Error('Inspection/BOM artifact identity mismatch');
  if(inspections.has(hash))throw Error('Ambiguous model-page inspection');
  inspections.set(hash,{envelope,bom:publicRoot+source.bom.path,href:publicRoot+source.receipt.path,sha256:source.receipt.sha256});
 }
 return inspections;
}
export function graphInsights(graph){
 if(!graph)return null;
 const observations=graphObservations(graph),ops=graph.nodes.map(n=>({...n,properties:observations.get(n.id).properties}));
 const ranges=[...new Set(ops.map(n=>n.op))].map(op=>({op,...summarizeOutputRanges(ops,op)})).filter(r=>r.ranges.length);
 return {ranges,scope:graph.scope,format:graph.format};
}
export function inspectionSummary(inspections,row){
 const inspection=inspections.get(row.artifact_sha256);if(!inspection)return null;
 const envelope=inspection.envelope;
 if(envelope.identity.format!==row.format||envelope.identity.byte_length!==row.facts.bytes)throw Error('Inspection scope mismatch');
 const findings=envelope.findings,ids=new Set(findings.map(f=>f.id));
 if(ids.size!==findings.length)throw Error('Duplicate inspection finding');
 return {href:inspection.href,bom:inspection.bom,sha256:inspection.sha256,
  version:envelope.provenance.analyzer_semantic_version,build:envelope.provenance.analyzer_build_commit,
  rulepack:envelope.provenance.rulepack_sha256,
  counts:{high:findings.filter(f=>['high','critical'].includes(f.severity)).length,
   defects:findings.filter(f=>f.finding_kind==='artifact_defect').length,
   cautions:findings.filter(f=>f.finding_kind==='caution').length,gaps:findings.filter(f=>f.finding_kind==='evidence_gap').length},
  findings:findings.map(({id,title,severity,finding_kind,evidence_class,summary,interpretation,recommendation})=>({id,title,severity,finding_kind,evidence_class,summary,interpretation,recommendation}))};
}
