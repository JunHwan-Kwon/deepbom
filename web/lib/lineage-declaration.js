import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
const digest=/^[a-f0-9]{64}$/,revision=/^[a-f0-9]{40,64}$/;
const relations=new Set(['quantized','converted','fine_tune','distillation','qat','adaround','base_model']);
/** A retained statement plus caller-pinned files, not publisher authentication. */
export function bindLineageDeclaration(declaration,receipt) {
  if(declaration?.schema!=='deepbom.lineage_declaration.v1'||!relations.has(declaration.relation))throw Error('Invalid lineage declaration contract.');
  for(const key of ['parent','child']){
    const r=declaration[key];if(!r||typeof r.repository!=='string'||!revision.test(r.revision)||!digest.test(r.artifact_sha256)||typeof r.path!=='string'||!r.path)throw Error('Declaration needs repository, exact revision, artifact path and SHA-256 for both endpoints.');
  }
  const source=declaration.source;
  if(!source||typeof source.url!=='string'||!/^https:\/\//.test(source.url)||!digest.test(source.sha256)||typeof source.raw_text!=='string'||source.raw_text.length>2*1024*1024||sha256TextHex(source.raw_text)!==source.sha256)throw Error('Declaration source bytes and digest do not agree.');
  let document;try{document=JSON.parse(source.raw_text);}catch{throw Error('Declaration source must be a retained JSON statement or Hub API response.');}
  const card=document.cardData||document,parents=Array.isArray(card.base_model)?card.base_model:[card.base_model];
  if(!parents.includes(declaration.parent.repository))throw Error('Retained source does not declare this parent repository.');
  if(document.id&&document.id!==declaration.child.repository)throw Error('Declaration source repository differs from child repository.');
  const relationAliases={finetune:'fine_tune',quantized:'quantized',distillation:'distillation',converted:'converted',qat:'qat',adaround:'adaround'};
  if(card.base_model_relation&&relationAliases[card.base_model_relation]!==declaration.relation)throw Error('Declaration relation differs from retained source relation.');
  if(document.sha&&document.sha!==declaration.child.revision)throw Error('Declaration source revision differs from child revision.');
  if(declaration.parent.artifact_sha256!==receipt.baseline.sha256||declaration.child.artifact_sha256!==receipt.candidate.sha256)throw Error('Declaration endpoints do not bind the compared files.');
  const nonConversion=['fine_tune','distillation','qat','adaround','base_model'].includes(declaration.relation);
  const status=nonConversion?'not_assessed_as_conversion':receipt.status==='consistent'?'consistent_under_conversion_hypothesis':receipt.status==='mismatch'?'inconsistent_under_conversion_hypothesis':'partially_assessed';
  return {schema:'deepbom.bound_lineage_declaration.v1',declaration_sha256:sha256TextHex(canonicalJson(declaration)),
    relation:declaration.relation,relation_basis:card.base_model_relation?'retained_source':'caller_hypothesis',parent:declaration.parent,child:declaration.child,source:{url:source.url,sha256:source.sha256,raw_text:source.raw_text},
    status,receipt_method:receipt.method_version,coverage:receipt.coverage,
    source_authentication:'not_established_by_self_digest',parent_revision_basis:declaration.parent_revision_basis||'caller_selected_exact_revision',
    boundary:'The retained statement is checked against these exact files. Repository-level base_model does not itself select the parent revision. Numerical agreement does not identify a unique historical parent or authenticate the statement author.'};
}
/** No transitive closure: only individually retained direct edges count. */
export function modelReach(models,bindings=[],snapshot=null) {
  const byRepo=new Map();for(const m of models){if(!byRepo.has(m.repository))byRepo.set(m.repository,[]);byRepo.get(m.repository).push(m);}
  return models.map(model=>{
    const declared=new Set(models.filter(m=>m.repository!==model.repository&&m.hub?.base_models?.includes(model.repository)).map(m=>m.repository));
    const direct=bindings.filter(b=>b.parent.repository===model.repository&&b.parent.revision===model.revision&&b.status==='consistent_under_conversion_hypothesis');
    const dedup=new Map(direct.map(b=>[b.child.artifact_sha256,b]));
    return {id:model.id,snapshot,declared_child_repositories:declared.size,numerically_consistent_artifacts:dedup.size,
      consistent_child_namespaces:new Set([...dedup.values()].map(b=>b.child.repository.split('/')[0])).size,
      observed_deployment_formats:[...new Set((byRepo.get(model.repository)||[]).filter(m=>m.revision===model.revision).map(m=>m.format).filter(Boolean))].sort(),
      denominator:{indexed_models:models.length,indexed_repositories:byRepo.size},
      boundary:'Separate finite-catalog observations, not an influence score. Identical child bytes count once. Namespaces are not verified independent organizations; no ancestry is propagated through intermediate edges.'};
  });
}
