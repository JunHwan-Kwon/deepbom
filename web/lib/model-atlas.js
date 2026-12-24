import {explainGraphSearch, SKELETON_METHOD} from './model-search-graph.js';
import {tensorCoordinate, rankSearch} from './model-search.js';
import {operatorFamily} from './operator-family.js';
import {searchScore} from './search-presentation.js';
import {taskEvidenceForGraph} from './model-task.js';
import {scalarDtypeBits} from './tensor-size.js';

// Navigation groups are not inferred ancestors. Keep their source on each node.
export const ATLAS_GROUPS = Object.freeze([
  ['language', 'Language', 'teal'], ['multimodal', 'Vision + language', 'violet'],
  ['robotics', 'Robotics + action', 'rose'],
  ['vision', 'Vision + convolution', 'blue'], ['audio', 'Speech + audio', 'amber'],
  ['embedding', 'Encoders + ranking', 'rose'], ['generation', 'Image + video', 'cyan'],
  ['other', 'Other structures', 'slate'],
]);

function category(model) {
  const task = String(model.task || '').toLowerCase();
  if (/^(robotics|vision-language-action)$/.test(task)) return ['robotics', 'Declared task'];
  if (/vision-language|image-text|video-text|image-to-text|visual-question-answering|any-to-any/.test(task)) return ['multimodal', 'Declared task'];
  if (/text-to-image|image-to-image|video/.test(task)) return ['generation', 'Declared task'];
  if (/speech|audio|voice/.test(task)) return ['audio', 'Declared task'];
  if (/feature-extraction|sentence-similarity|text-ranking/.test(task)) return ['embedding', 'Declared task'];
  if (/text-generation|text2text|fill-mask/.test(task)) return ['language', 'Declared task'];
  if (/image|detection|segmentation|classification|depth|keypoint/.test(task) && !/text|token/.test(task)) return ['vision', 'Declared task'];
  const arch = (model.summary?.declared_architecture || []).join(' ').toLowerCase();
  if (/whisper|wav2vec|speech/.test(arch)) return ['audio', 'Declared architecture'];
  if (/vision|vlmodel|qwen.*vl|llava|paligemma/.test(arch)) return ['multimodal', 'Declared architecture'];
  if (/causallm/.test(arch)) return ['language', 'Declared architecture'];
  if (/bert|embedding/.test(arch)) return ['embedding', 'Declared architecture'];
  if ((model.summary?.graph?.operators || []).some(op => /conv/i.test(op))) return ['vision', 'Convolution operators; task not established'];
  return ['other', 'No task group established'];
}

export function buildModelAtlas(models, snapshot) {
  const counts=new Map();for(const m of models)counts.set(m.repository,(counts.get(m.repository)||0)+1);
  const nodes = models.map(model => {
    const [group, basis] = category(model);
    const variant=counts.get(model.repository)>1?model.evidence?.source_descriptor?.path?.split('/').at(-1):null;
    const compact=variant?.replace(/\.(gguf|onnx)$/,'').replace(model.repository.split('/').at(-1).replace(/-GGUF$/,''),'').replace(/^[-_]/,'').replace('_model','');
    return {id:model.id, label:model.repository+(counts.get(model.repository)>1?' · '+(model.evidence?.source_descriptor?.path?.split('/').at(-1)||model.revision.slice(0,8)):''), repository:model.repository, short_label:compact?compact+' · '+model.repository.split('/').at(-1):null, revision:model.revision, group, basis,
      format:model.format || (model.summary?.graph ? 'graph' : 'weights'),
      graph:Boolean(model.summary?.graph), tensors:model.summary.tensor_count,
      architecture:model.summary.declared_architecture || [], task:model.task || null};
  }).sort((a,b) => a.label.localeCompare(b.label) || a.id.localeCompare(b.id));
  const byRepo = new Map(), byHash = new Map(), digest=/^[a-f0-9]{64}$/;
  for (const m of models) {
    if (!byRepo.has(m.repository)) byRepo.set(m.repository, []);
    byRepo.get(m.repository).push(m);
    if (digest.test(m.artifact_sha256 || '')) {
      if (!byHash.has(m.artifact_sha256)) byHash.set(m.artifact_sha256, []);
      byHash.get(m.artifact_sha256).push(m);
    }
  }
  const declarations = [], comparisons = [], seen = new Set();
  for (const model of models) {
    for (const parent of model.hub?.base_models || []) declarations.push({
      child:model.id, parent_repository:parent, parents:(byRepo.get(parent) || []).map(m=>m.id),
      relation:model.hub.base_model_relation || 'base_model', source:model.source_url,
      observed_at:model.hub.observed_at,
    });
    for (const receipt of model.pair_evidence || []) {
      if (!digest.test(receipt.receipt_sha256 || '') || seen.has(receipt.receipt_sha256)) continue;
      seen.add(receipt.receipt_sha256);
      const parents = byHash.get(receipt.parent?.artifact_sha256) || [];
      const children = byHash.get(receipt.child?.artifact_sha256) || [];
      for (const a of parents) for (const b of children) if (a.id !== b.id) comparisons.push({
        from:a.id, to:b.id, method:receipt.method, status:receipt.status,
        receipt_sha256:receipt.receipt_sha256, path:receipt.path,
      });
    }
  }
  return {schema:'deepbom.model_atlas.v1', snapshot, nodes, declarations, comparisons,
    groups:ATLAS_GROUPS.map(([id,label,color])=>({id,label,color,count:nodes.filter(n=>n.group===id).length})).filter(g=>g.count),
    boundary:'Groups organize recorded tasks and architectures. Branch spacing and position do not encode ancestry, time or a similarity score.'};
}

export function radialAtlasLayout(atlas) {
  const gap = .075, total = atlas.nodes.length, available = Math.PI * 2 - gap * atlas.groups.length;
  let angle = -Math.PI / 2;
  const nodes = [], groups = [];
  for (const group of atlas.groups) {
    const members = atlas.nodes.filter(n=>n.group===group.id), span = available * members.length / Math.max(1,total);
    groups.push({...group, start:angle, end:angle+span, angle:angle+span/2});
    members.forEach((node,i)=>nodes.push({...node, angle:angle+span*(i+.5)/members.length}));
    angle += span + gap;
  }
  return {nodes, groups};
}

function tensorComponents(profile) {
  const groups = new Map();
  for (const tensor of profile.tensors) {
    const coordinate = tensorCoordinate(tensor.name);
    // Known numbered layers retain their identity. Other names retain a prefix.
    const name = tensor.name;
    const block = name.match(/^(.*?(?:block|blocks|layers|layer|blk|h)\.\d+)(?:\.|$)/);
    const key = block?.[1] || name.split('.').slice(0,-1).slice(0,2).join('.') || '(root)';
    if (!groups.has(key)) groups.set(key,{id:key, label:key.replace(/^model\./,''), unit:'named tensors', count:0, elements:0n, features:new Map(), names:new Set(), dtypes:new Set(), examples:[]});
    const g = groups.get(key), feature = JSON.stringify([coordinate.template,tensor.shape]);
    g.count++; g.elements += BigInt(tensor.elements);
    g.names.add(name.slice(key==='(root)'?0:key.length+1).split('.')[0]);g.dtypes.add(tensor.dtype);
    g.features.set(feature,(g.features.get(feature)||0)+1);
    if (g.examples.length<5) g.examples.push({name:tensor.name,shape:tensor.shape,dtype:tensor.dtype});
  }
  return [...groups.values()].sort((a,b)=>a.label.localeCompare(b.label,undefined,{numeric:true})).map(({names,dtypes,...g})=>({...g,descriptor:`${[...names].sort().join(' · ')} | ${[...dtypes].sort().join(' / ')} | ${g.elements.toLocaleString()} stored values`,elements:String(g.elements),features:[...g.features]}));
}

function patternContext(op, operators) {
  const side = direction => (op?.[direction] || []).map(id => {
    const near=operators.get(id),far=[...new Set((near?.[direction] || []).map(id=>operators.get(id)?.op).filter(Boolean))].sort().join(' + ');
    return direction==='incoming' ? `${far || 'Boundary'} → ${near?.op}` : `${near?.op} → ${far || 'Boundary'}`;
  }).sort().join(' / ') || 'Boundary';
  return `Upstream: ${side('incoming')}. Downstream: ${side('outgoing')}.`;
}

export function modelComponents(profile, corpus=null) {
  if (!profile.graph) return {kind:'tensors', label:'Named tensor groups',
    boundary:'Groups follow serialized tensor names. They show containment, not execution order or a reconstructed compute graph.',
    count:profile.tensors.length, groups:tensorComponents(profile)};
  const trace = explainGraphSearch(profile.graph, profile.graph, {basis:'skeleton',corpus});
  const operators = new Map(trace.query.map(op=>[op.id,op]));
  const composition=new Map(),design=new Map();for(const op of trace.query){
    composition.set(op.op,(composition.get(op.op)||0)+1);
    for(const p of op.properties||[])if(['kernel','stride'].includes(p.field)){const key=`${op.op} · ${p.field} ${p.value}`;design.set(key,(design.get(key)||0)+1);}
  }
  return {kind:'graph', label:'Repeated compute patterns', method:SKELETON_METHOD,
    design:[...design].sort(([a],[b])=>a.localeCompare(b)), composition:[...composition].sort((a,b)=>b[1]-a[1]), retained:trace.query.length,
    boundary:'Two-hop compute patterns may overlap; they are not distinct architecture blocks.',
    count:profile.graph.nodes.length, groups:trace.rows.filter(row=>row.radius===2).sort((a,b)=>b.query.length-a.query.length||a.key.localeCompare(b.key)).map(row=>({
      id:row.key, label:row.label, context:patternContext(operators.get(row.query[0]),operators), descriptor:(operators.get(row.query[0])?.properties || []).filter(p=>['kernel','stride','padding'].includes(p.field)).map(p=>p.field+' '+p.value).join(' · '), family:operatorFamily(operators.get(row.query[0])?.op), count:row.query.length, unit:'occurrences',
      locations:row.query, features:[[row.key,row.query.length]],
      examples:row.query.slice(0,5).map(id=>({id,op:operators.get(id)?.op,properties:operators.get(id)?.properties || []})),
    })).sort((a,b)=>['convolution','matrix','reduction'].includes(b.family)-['convolution','matrix','reduction'].includes(a.family)||b.count-a.count||a.id.localeCompare(b.id))};
}

export function componentPeers(component, kind, models, excludeId) {
  const rows = [];
  for (const model of models) {
    if (model.id===excludeId) continue;
    const graph = model.summary.graph;
    if (kind==='graph' && graph?.width_independent_method!==SKELETON_METHOD) continue;
    const inventory = new Map();
    if (kind==='graph') for (const key of graph.width_independent) inventory.set(key,(inventory.get(key)||0)+1);
    else for (const [key,count] of model.summary.template_features || []) inventory.set(key,count);
    let matched=0, denominator=0;
    for (const [key,count] of component.features) {denominator+=count;matched+=Math.min(count,inventory.get(key)||0);}
    if (matched) rows.push({id:model.id,label:model.repository,matched,total:denominator,
      coverage:100*matched/denominator,occurrences:kind==='graph'?inventory.get(component.id):null});
  }
  return rows.sort((a,b)=>b.coverage-a.coverage||a.label.localeCompare(b.label));
}

export function globeSummary(profile) {
  const constants=new Map();
  if(profile.graph)for(const n of profile.graph.nodes)for(const t of n.inputs)if(t.initializer){
    const prior=constants.get(t.tensor);
    constants.set(t.tensor,prior&&JSON.stringify([prior.shape,prior.dtype])!==JSON.stringify([t.shape,t.dtype])?{shape:null,dtype:'UNKNOWN'}:t);
  }
  const tensors=profile.graph?[...constants.values()]:[...profile.tensors,...(profile.excluded_tensors||[])],dtypes=new Map();
  let values=0n,bytes=0n,unknown=0,unknownShape=false;
  for(const t of tensors){
    const dtype=t.dtype||'UNKNOWN',shape=t.shape,bits=scalarDtypeBits(dtype);
    dtypes.set(dtype,(dtypes.get(dtype)||0)+1);
    if(!Array.isArray(shape)||[...shape].some(d=>!Number.isSafeInteger(d)||d<0)){unknown++;unknownShape=true;continue;}
    const count=shape.reduce((n,d)=>n*BigInt(d),1n);values+=count;
    if(bits)bytes+=(count*BigInt(bits)+7n)/8n;else unknown++;
  }
  return {basis:profile.graph?'serialized_constants':'named_tensors',tensor_count:tensors.length,selected_file_count:Array.isArray(profile.scope?.selected_files)?profile.scope.selected_files.length:null,
    elements:unknownShape?null:String(values),dtypes:[...dtypes].sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])),logical_bytes:unknown?null:String(bytes),unknown_size_tensors:unknown,
    boundary:(profile.graph?'Initializer inputs include bias and shape constants. ':'Tensor inventory includes unknown shapes. ')+ 'Logical bytes exclude file headers and runtime memory.'};
}

export function inspectAtlasModel(profile, model, index, components=modelComponents(profile,index.graph_corpus)) {
  const basis = profile.graph ? 'skeleton' : 'tensor';
  const ranked=rankSearch(profile.summary,index.models,index.graph_corpus).filter(r=>r.id!==model.id),coverage={};
  const neighborsFor = basis => {
    const rows=ranked.map(r=>({id:r.id,...searchScore(r.comparison,basis)}));
    coverage[basis]={assessed:rows.filter(r=>r.value!==null).length,not_assessed:rows.filter(r=>r.value===null).length,zero:rows.filter(r=>r.value===0).length};
    return rows.filter(r=>r.value>0).sort((a,b)=>b.value-a.value||a.id.localeCompare(b.id))
      .map(({id,value,label,metric})=>({id,score:value,label,query_coverage:metric?.query_coverage,candidate_coverage:metric?.candidate_coverage}));
  };
  const relations={structure:neighborsFor('skeleton'),tensor:neighborsFor('tensor')},neighbors=basis==='skeleton'?relations.structure:relations.tensor;
  return {id:model.id, identity:profile.identity, basis, neighbors, relations, coverage, globe_summary:globeSummary(profile),
    task_evidence:taskEvidenceForGraph(profile.graph,model.task?[{task:model.task,field:model.evidence?.source_descriptor?.task_field||'pipeline_tag',source:model.evidence?.source_descriptor?.task_source?.url||model.hub?.source_url||model.source_url}]:[]),
    components:{...components,groups:components.groups.map(({features,...g})=>g)}};
}
