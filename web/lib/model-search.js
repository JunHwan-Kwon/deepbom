import {graphSummary,compareGraphSummaries,compareGraphs,validateGraph} from './model-search-graph.js';
// Search method v1: tensor namespace/shape evidence, never inferred training ancestry.
export const SEARCH_METHOD = 'deepbom.model_search_method.v1';
export const SEARCH_PROFILE = 'deepbom.model_search_profile.v1';
export const SPREAD_THRESHOLD = 80;
const digestPattern = /^[a-f0-9]{64}$/;
const compareText = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const nonnegative = value => typeof value === 'number' && Number.isFinite(value) && value >= 0;
const percent = (a, b) => b === 0n ? null : Number(a * 1000000n / b) / 10000;
const encoded = value => JSON.stringify(value);

// These are explicitly name-derived matching aliases. They do not establish op semantics.
export function tensorCoordinate(name) {
  let path = String(name).replaceAll('/', '.').replace(/^module\./, '');
  const layer = path.match(/(?:^|\.)(?:layers?|blocks?|h|blk)\.(\d+)\.(.+)$/);
  if (layer) {
    const prefix = path.slice(0, layer.index);
    const stream = /vision|visual|image/i.test(prefix) ? 'vision' : /encoder/i.test(prefix) ? 'encoder' : /decoder/i.test(prefix) ? 'decoder' : 'body';
    path = `${stream}.block.${layer[1]}.${layer[2]}`;
  }
  path = path.replace(/\bself_attn\b|\battn\b/g, 'attention')
    .replace(/\b(?:q_proj|query)\b/g, 'query').replace(/\b(?:k_proj|key)\b/g, 'key')
    .replace(/\b(?:v_proj|value)\b/g, 'value').replace(/\b(?:o_proj|out_proj)\b/g, 'output')
    .replace(/\battn_q\b/g, 'attention.query').replace(/\battn_k\b/g, 'attention.key')
    .replace(/\battn_v\b/g, 'attention.value').replace(/\battn_output\b/g, 'attention.output')
    .replace(/\bffn_gate\b/g, 'mlp.gate_proj').replace(/\bffn_up\b/g, 'mlp.up_proj').replace(/\bffn_down\b/g, 'mlp.down_proj');
  const template = path.replace(/\bblock\.\d+\./g, 'block.#.');
  const block = path.match(/^(.*?\.block\.\d+)(?:\.|$)/)?.[1];
  const module = block || path.split('.').slice(0, -1).join('.') || '(root)';
  return {path, template, module};
}

function add(map, key, elements = 0n) {
  const row = map.get(key) || [key, 0, 0n]; row[1]++; row[2] += elements; map.set(key, row);
}
function finish(map) {return [...map.values()].sort((a,b) => compareText(a[0], b[0])).map(([key,count,elements]) => [key,count,String(elements)]);}
function declaredArchitecture(config) {
  const values = new Set();
  for (const value of [config, config?.text_config, config?.vision_config, config?.encoder, config?.decoder]) {
    if (!value || typeof value !== 'object') continue;
    if (typeof value.model_type === 'string') values.add(value.model_type);
    for (const item of Array.isArray(value.architectures) ? value.architectures : []) if (typeof item === 'string') values.add(item);
  }
  return [...values].sort(compareText);
}

export function buildSearchProfile({identity = {}, tensors, configuration = {}, scope = {}, provenance = [], graph = null}) {
  if (!Array.isArray(tensors) || tensors.length > 1000000) throw Error('A bounded tensor inventory is required (maximum 1,000,000 records).');
  const shapes = new Map(), templates = new Map(), storage = new Map(), layout = new Map(), modules = new Map();
  let total = 0n, hashCount = 0, excluded = 0;
  const records = [], excludedTensors = [];
  const exclude = tensor => {excluded++;excludedTensors.push({name:typeof tensor?.name==='string'?tensor.name:null,shape:Array.isArray(tensor?.shape)?tensor.shape.slice(0,65):null,dtype:String(tensor?.dtype??'UNKNOWN').slice(0,128)});};
  for (let i = 0; i < tensors.length; i++) {
    const tensor = tensors[i];
    if (!tensor || typeof tensor !== 'object' || !Array.isArray(tensor.shape) || tensor.shape.length > 64
      || tensor.shape.some(d => !Number.isSafeInteger(d) || d < 0)) {exclude(tensor); continue;}
    if (typeof tensor.name !== 'string' || !tensor.name.trim()) {exclude(tensor); continue;}
    const name = tensor.name;
    if (name.length > 4096) throw Error('Tensor name exceeds the search limit.');
    const shape = [...tensor.shape], dtype = String(tensor.dtype ?? 'UNKNOWN').toUpperCase();
    if (dtype.length > 128) throw Error('Tensor dtype exceeds the search limit.');
    const elements = shape.reduce((n,d) => n * BigInt(d), 1n);
    const coordinate = tensorCoordinate(name), shapeKey = encoded(shape), templateKey = encoded([coordinate.template,shape]);
    const suppliedDigest = tensor.payload_sha256 || tensor.numerical_integrity?.payload_sha256;
    const payload = digestPattern.test(suppliedDigest) ? suppliedDigest : null;
    const stats = tensor.numerical_statistics || tensor.numerical_integrity?.statistics;
    const constant = tensor.constant === true || stats?.all_zero === true || stats?.constant_finite === true;
    const record = {name, path: coordinate.path, module: coordinate.module, shape, dtype,
      elements: String(elements), payload_sha256: payload, constant,
      file: typeof tensor.shard_path === 'string' ? tensor.shard_path : typeof tensor.file === 'string' ? tensor.file : null};
    records.push(record); total += elements; if (payload) hashCount++;
    add(shapes,shapeKey,elements); add(templates,templateKey,elements); add(storage,encoded([coordinate.template,shape,dtype]),elements); add(layout,encoded([coordinate.path,shape]),elements);
    if (!modules.has(coordinate.module)) modules.set(coordinate.module,{name:coordinate.module, tensor_count:0, elements:0n});
    const group = modules.get(coordinate.module); group.tensor_count++; group.elements += elements;
  }
  if (!records.length && !graph) throw Error('No tensors with concrete, nonnegative integer shapes were found. Export a tensor inventory from the workspace.');
  const summary = {tensor_count:records.length, excluded_tensor_count:excluded, elements:String(total), payload_hash_count:hashCount,
    shape_features:finish(shapes), template_features:finish(templates), storage_features:finish(storage), layout_features:finish(layout),
    modules:[...modules.values()].map(row=>({...row,elements:String(row.elements)})), declared_architecture:declaredArchitecture(configuration),
    dtypes:[...new Set(records.map(r=>r.dtype))].sort(compareText)};
  if(graph)summary.graph=graphSummary(validateGraph(graph));
  return {...(graph?{graph}:{}),schema:SEARCH_PROFILE, method:SEARCH_METHOD, identity:{...identity}, scope:{...scope}, provenance,
    configuration, summary, tensors:records, excluded_tensors:excludedTensors,
    boundary:graph?'Serialized graph and tensor observations, with explicit normalization and unmatched coverage. No inference of training history.':'Name-derived tensor structure is not an executable graph or proof of ancestry. Digest equality means identical typed serialized tensor bytes; differing hashes provide no numerical distance. Local inputs remain local.'};
}

function intersection(left, right, allowMatch = () => true) {
  const rightRows = new Map(right.map(row=>[row[0],row]));
  let shared = 0, leftCount = 0, rightCount = 0, sharedElements = 0n, leftElements = 0n, rightElements = 0n;
  for (const [,count,elements] of right) {rightCount += count; rightElements += BigInt(elements);}
  for (const [key,count,elements] of left) {
    leftCount += count; leftElements += BigInt(elements);
    const other = rightRows.get(key); if (!other || !allowMatch(key)) continue;
    const common = Math.min(count,other[1]); shared += common;
    // Every member of a signature has the same exact shape cardinality.
    if (count) sharedElements += BigInt(elements) / BigInt(count) * BigInt(common);
  }
  return {matched_tensors:shared, query_tensors:leftCount, candidate_tensors:rightCount,
    similarity:percent(2n*BigInt(shared),BigInt(leftCount+rightCount)),
    query_coverage:percent(BigInt(shared),BigInt(leftCount)), candidate_coverage:percent(BigInt(shared),BigInt(rightCount)),
    matched_elements:String(sharedElements),query_elements:String(leftElements),candidate_elements:String(rightElements),
    element_similarity:percent(2n*sharedElements,leftElements+rightElements),
    query_element_coverage:percent(sharedElements,leftElements),candidate_element_coverage:percent(sharedElements,rightElements)};
}

export function compareSearchSummaries(query,candidate,corpus=null) {
  return {method:SEARCH_METHOD,
    structure:intersection(query.template_features,candidate.template_features),
    positions:query.layout_features && candidate.layout_features ? intersection(query.layout_features,candidate.layout_features) : null,
    shapes:intersection(query.shape_features,candidate.shape_features),
    storage:intersection(query.storage_features,candidate.storage_features,key=>JSON.parse(key)[2]!=='UNKNOWN'),
    graph_similarity:query.graph&&candidate.graph?compareGraphSummaries(query.graph,candidate.graph,corpus):null, ancestry:'not_inferred',
    scope:{query_excluded:query.excluded_tensor_count,candidate_excluded:candidate.excluded_tensor_count}};
}

// One-to-one alignment: consume each candidate at most once, including duplicate names.
export function compareSearchProfiles(query,candidate,{corpus=null}={}) {
  const buckets = new Map(), used = new Set(), rows = [], modules = new Map();
  candidate.tensors.forEach((t,i)=>{const key=encoded([t.path,t.shape]);if(!buckets.has(key))buckets.set(key,[]);buckets.get(key).push(i);});
  let comparable=0,equal=0,nonconstantComparable=0,nonconstantEqual=0;
  const account = (left,right,status) => {
    const name = left?.module || right.module;
    if(!modules.has(name))modules.set(name,{name,query_tensors:0,candidate_tensors:0,matched_tensors:0,same_dtype:0,equal_payload:0,compared_payload:0});
    const group=modules.get(name);if(left)group.query_tensors++;if(right)group.candidate_tensors++;
    let payload='not_compared';
    if(left&&right){group.matched_tensors++;if(left.dtype===right.dtype)group.same_dtype++;
      if(left.dtype!=='UNKNOWN'&&left.dtype===right.dtype&&left.payload_sha256&&right.payload_sha256){
        comparable++;group.compared_payload++;payload=left.payload_sha256===right.payload_sha256?'equal':'different';
        if(payload==='equal'){equal++;group.equal_payload++;}
        if(!left.constant&&!right.constant){nonconstantComparable++;if(payload==='equal')nonconstantEqual++;}
      }
    }
    rows.push({query:left?{name:left.name,file:left.file,shape:left.shape,dtype:left.dtype}:null,
      candidate:right?{name:right.name,file:right.file,shape:right.shape,dtype:right.dtype}:null,module:name,status,payload});
  };
  for(const left of query.tensors){
    const options=(buckets.get(encoded([left.path,left.shape]))||[]).filter(i=>!used.has(i));
    const index=options.find(i=>left.dtype===candidate.tensors[i].dtype&&left.payload_sha256&&left.payload_sha256===candidate.tensors[i].payload_sha256)
      ?? options.find(i=>left.dtype===candidate.tensors[i].dtype) ?? options[0];
    if(index===undefined)account(left,null,'query_only');else{used.add(index);account(left,candidate.tensors[index],'name_and_shape');}
  }
  candidate.tensors.forEach((right,i)=>{if(!used.has(i))account(null,right,'candidate_only');});
  return {...compareSearchSummaries(query.summary,candidate.summary,corpus),
    graph:query.graph&&candidate.graph?{raw:compareGraphs(query.graph,candidate.graph,{corpus}),compute_skeleton:compareGraphs(query.graph,candidate.graph,{view:'compute_skeleton',corpus})}:null,
    modules:[...modules.values()].map(row=>({...row,similarity:percent(2n*BigInt(row.matched_tensors),BigInt(row.query_tensors+row.candidate_tensors))})),
    payload:{compared_tensors:comparable,equal_tensors:equal,different_tensors:comparable-equal,
      not_known_constant_compared:nonconstantComparable,not_known_constant_equal:nonconstantEqual,
      equality_percent:percent(BigInt(equal),BigInt(comparable)),
      query_hash_coverage:percent(BigInt(comparable),BigInt(query.summary.tensor_count)),
      candidate_hash_coverage:percent(BigInt(comparable),BigInt(candidate.summary.tensor_count)),
      numerical_similarity:null}, rows,
    identities:{query:query.identity,candidate:candidate.identity},
    evidence:{query:{scope:query.scope,provenance:query.provenance},candidate:{scope:candidate.scope,provenance:candidate.provenance}}};
}

export function rankSearch(query,models,corpus=null) {
  return models.map(model=>({id:model.id,comparison:compareSearchSummaries(query,model.summary,corpus)}))
    .sort((a,b)=>(b.comparison.graph_similarity?.operator_family_graph?.rarity_weighted_similarity??b.comparison.graph_similarity?.similarity??-1)-(a.comparison.graph_similarity?.operator_family_graph?.rarity_weighted_similarity??a.comparison.graph_similarity?.similarity??-1) || (b.comparison.structure.similarity??-1)-(a.comparison.structure.similarity??-1)
      ||(b.comparison.shapes.similarity??-1)-(a.comparison.shapes.similarity??-1)||compareText(a.id,b.id));
}

export function scoreImpact(models,{threshold=SPREAD_THRESHOLD}={}) {
  if(!nonnegative(threshold)||threshold>100)throw Error('Spread threshold must be between 0 and 100.');
  const publishers=[...new Set(models.map(m=>m.repository.split('/')[0]))];
  const declaredCounts=new Map(models.map(m=>[m.repository,new Set(models.filter(child=>child.repository!==m.repository&&child.hub.base_models.includes(m.repository)).map(child=>child.repository)).size]));
  return models.map(model=>{
    const otherPublishers=publishers.filter(p=>p!==model.repository.split('/')[0]),best=new Map(),related=[];
    for(const other of models){
      if(other.id===model.id)continue;
      const publisher=other.repository.split('/')[0];
      const similarity=intersection(model.summary.template_features,other.summary.template_features).similarity;
      if(similarity!=null&&similarity>=threshold){related.push({id:other.id,similarity});if(otherPublishers.includes(publisher))best.set(publisher,Math.max(best.get(publisher)||0,similarity));}
    }
    const score=otherPublishers.length?[...best.values()].reduce((a,b)=>a+b,0)/otherPublishers.length:null;
    return {id:model.id,score,related:related.sort((a,b)=>b.similarity-a.similarity||compareText(a.id,b.id)),
      declared_children:declaredCounts.get(model.repository),structurally_related_publishers:best.size,
      compared_publishers:otherPublishers.length,threshold,method:SEARCH_METHOD};
  }).sort((a,b)=>(b.score??-1)-(a.score??-1)||compareText(a.id,b.id));
}

export function validateSearchProfile(document) {
  if(document?.schema!==SEARCH_PROFILE||document.method!==SEARCH_METHOD)throw Error('Unsupported search profile or method.');
  if(!Array.isArray(document.tensors)||document.excluded_tensors!=null&&!Array.isArray(document.excluded_tensors))throw Error('Invalid profile tensor inventory.');
  const rebuilt=buildSearchProfile({identity:document.identity,tensors:[...document.tensors,...(document.excluded_tensors||[])],configuration:document.configuration,scope:document.scope,provenance:document.provenance,graph:document.graph||null});
  // Imported summaries and scores are never trusted; derive them from the supplied tensor rows.
  return rebuilt;
}
