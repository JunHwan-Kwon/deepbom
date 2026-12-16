import {HYPOTHESIS_LABELS} from './search-presentation.js';

const hashOf = value => value?.artifact_sha256;
const pairKey = (a,b) => `weights:${a}:${b}`;
const labelOf = value => value.repository || value.label || 'Local file';
const stages = [['reference','Reference files'],['converted','Conversion candidates'],['quantized','Quantized candidates'],['neighbors','Structural neighbors'],['local','Your file']];
export const cliStatusCode = status => ({consistent:0,match:0,mismatch:2,incomplete:3,not_assessed:3})[status] ?? null;
export function receiptTotals(pair) {
  const rows=Object.values(pair.parameter_coverage||{});
  return {matched:rows.reduce((n,r)=>n+r.matched,0),total:rows.reduce((n,r)=>n+r.total,0),outOfBound:rows.reduce((n,r)=>n+r.out_of_bound,0),unassessed:rows.reduce((n,r)=>n+r.unmatched+r.not_assessed,0),unmatchedReference:pair.coverage?.unmatched_baseline?.length??null};
}

export function receiptOutcome(pair) {
  const t = receiptTotals(pair), reasons = [];
  if (t.outOfBound) reasons.push(`${t.outOfBound} tensors disagree`);
  else if (pair.status === 'mismatch') reasons.push('Recorded numerical disagreement; inspect the receipt');
  else if (t.total > 0 && t.matched === t.total) reasons.push('Paired values agree');
  else reasons.push('Comparison incomplete');
  if (t.unassessed) reasons.push(`${t.unassessed} candidate tensors not assessed`);
  if (t.unmatchedReference) reasons.push(`${t.unmatchedReference} reference tensors not paired`);
  else if (t.unmatchedReference == null) reasons.push('Reference coverage not recorded here');
  return reasons.join(' · ');
}

// Stages describe comparison roles, never inferred chronology or ancestry.
export function relationshipData({models,query=null,queryId=null,ranked=new Map(),scoreOf=()=>({value:null}),scope='recorded'}={}) {
  const byHash=new Map(models.filter(m=>hashOf(m)).map(m=>[hashOf(m),m])),byRepo=new Map(models.map(m=>[m.repository,m])),byId=new Map(models.map(m=>[m.id,m]));
  const nodes=new Map(),edges=new Map(),receipts=new Map();
  for(const model of models)for(const pair of model.pair_evidence||[])receipts.set(pair.receipt_sha256,pair);
  const queryModel=models.find(m=>m.id===queryId),local=Boolean(query?.identity?.local),queryHash=hashOf(query?.identity),anchor=queryModel||query?.identity;
  function addNode(value,stage){
    const known=value.declarationOnly?null:(byHash.get(hashOf(value))||byRepo.get(value.repository)),key=value.declarationOnly?`repository:${value.repository}`:hashOf(value)||known?.artifact_sha256||value.repository||'local';
    const node=nodes.get(key)||{key,label:labelOf(value),modelId:known?.id,format:known?.format||value.format||'',revision:value.revision||known?.revision||null,sha256:hashOf(value)||known?.artifact_sha256||null,publisher:labelOf(value).includes('/')?labelOf(value).split('/')[0]:'Local file',stage};
    if(stage==='reference'&&node.stage==='neighbors')node.stage=stage;
    nodes.set(key,node);return key;
  }
  let selectedPairs=[...receipts.values()];
  if(anchor){
    const connected=new Set([queryHash]);
    // Show the complete recorded comparison family, including alternate exports.
    let changed=true;while(changed){changed=false;for(const p of selectedPairs)if(connected.has(hashOf(p.parent))||connected.has(hashOf(p.child)))for(const x of [p.parent,p.child])if(!connected.has(hashOf(x))){connected.add(hashOf(x));changed=true;}}
    selectedPairs=selectedPairs.filter(p=>connected.has(hashOf(p.parent))||connected.has(hashOf(p.child)));
  }
  for(const pair of selectedPairs){
    const a=addNode(pair.parent,'reference'),childModel=byHash.get(hashOf(pair.child));
    const quantized=(pair.candidate_weight_dtypes||childModel?.summary.dtypes||[]).some(t=>/^(U?INT[248]|I[248]|Q[248])/i.test(t));
    const b=addNode(pair.child,quantized?'quantized':'converted'),key=pairKey(a,b);
    const edge=edges.get(key)||{key,kind:'arithmetic',from:a,to:b,receipts:[]};edge.receipts.push(pair);edges.set(key,edge);
  }
  const declarations=anchor?(queryModel?[queryModel,...models.filter(m=>m.hub.base_models.includes(queryModel.repository))]:[]):scope==='declared'?models:[];
  for(const model of declarations)for(const parent of model.hub.base_models||[]){
    if(queryModel&&model!==queryModel&&parent!==queryModel.repository)continue;
    const a=addNode({repository:parent,declarationOnly:true},'reference'),b=addNode(model,'converted');
    const key=`declared:${a}:${b}`;edges.set(key,{key,kind:'declared',from:a,to:b,relation:model.hub.base_model_relation,source:model.license_url,observed:model.hub.observed_at});
  }
  if(anchor){
    const a=addNode({...anchor,repository:queryModel?.repository||anchor.repository,label:anchor.label},local?'local':'reference');
    if(local){nodes.get(a).stage='local';nodes.get(a).label=anchor.label||'Your file';nodes.get(a).modelId=null;nodes.get(a).publisher='Local file';}
    const neighbors=[...ranked].map(([id,comparison])=>({id,score:scoreOf(comparison)}))
      .filter(({id,score})=>score.value>0&&id!==queryId&&byId.has(id)&&!(queryHash&&hashOf(byId.get(id))===queryHash))
      .sort((a,b)=>Number(b.score.comparable==='graph')-Number(a.score.comparable==='graph')||b.score.value-a.score.value||byId.get(a.id).repository.localeCompare(byId.get(b.id).repository)).slice(0,5);
    for(const {id,score}of neighbors){const b=addNode(byId.get(id),'neighbors');if(a===b)continue;
      const key=`structure:${a}:${b}`;edges.set(key,{key,kind:'structure',from:a,to:b,score:score.value,metric:score.label,queryCoverage:score.metric?.query_coverage,candidateCoverage:score.metric?.candidate_coverage});}

  }
  for(const e of edges.values())if(e.kind==='arithmetic'){
    const outcomes=new Set(e.receipts.map(r=>r.status));e.mixed=outcomes.size>1;
    e.tone=e.mixed?'mixed':outcomes.has('mismatch')?'contradiction':[...outcomes].every(x=>['consistent','match'].includes(x))?'agreement':'incomplete';
    e.label=e.mixed?`Mixed outcomes · ${e.receipts.length} hypotheses`:e.tone==='agreement'?'Paired values agree':e.tone==='contradiction'?'Numerical disagreement':'Incomplete comparison';
  }
  return {nodes:[...nodes.values()],edges:[...edges.values()],stages:stages.filter(([id])=>[...nodes.values()].some(n=>n.stage===id))};
}

const el=(tag,value,cls)=>{const n=document.createElement(tag);if(value!=null)n.textContent=value;if(cls)n.className=cls;return n;};
const percent=v=>Number.isFinite(v)?`${v.toFixed(2)}%`:'Not assessed';
const receiptUrl=p=>`https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/${p.path}`;
export function mountRelationshipMap(root,options){
  const data=relationshipData(options),nodes=new Map(data.nodes.map(n=>[n.key,n]));
  root.replaceChildren();root.className='relationship-map';root.dataset.stageCount=data.stages.length;
  const legend=el('div',null,'relationship-legend');
  for(const [kind,label]of [['declared','Publisher declaration'],['structure','Structural similarity · no ancestry direction'],['arithmetic','Arithmetic comparison · inspect the hypotheses']]){const item=el('span',label);item.dataset.kind=kind;legend.append(item);}
  root.append(legend,el('p','Select a card or line to inspect its evidence. Columns show comparison roles, not dates.','note'));
  if(!data.nodes.length){root.append(el('p','No recorded comparisons in this view. Select a public model to explore its declarations and structural neighbors.'));return {destroy(){},selectPair(){return false;}};}
  const content=el('div',null,'relationship-content'),scroll=el('div',null,'relationship-scroll'),board=el('div',null,'relationship-board'),detail=el('section',null,'relationship-detail');
  detail.setAttribute('aria-label','Selected relationship evidence');detail.tabIndex=-1;
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.classList.add('relationship-lines');svg.setAttribute('aria-hidden','true');
  board.style.setProperty('--stage-count',data.stages.length);board.append(svg);const cards=new Map();
  function modelCard(node){const card=el('article',null,'relationship-node');card.dataset.relationshipNode=node.key;card.dataset.stage=node.stage;card.append(el('small',node.stage==='local'?'Private comparison input':node.publisher),el('strong',node.label));
    const info=[node.format?.toUpperCase(),node.revision?`rev ${node.revision.slice(0,10)}`:null].filter(Boolean).join(' · ');if(info)card.append(el('span',info));
    const edge=data.edges.find(e=>e.kind==='structure'&&e.to===node.key)||data.edges.find(e=>e.to===node.key);
    if(edge){const choose=el('button',edge.kind==='structure'?`${percent(edge.score)} · inspect similarity`:'Inspect relationship','relationship-node-evidence');choose.type='button';choose.onclick=()=>select(edge.key,{focus:true});card.append(choose);card.addEventListener('click',event=>{if(!event.target.closest('button,a'))select(edge.key);});}
    const model=options.models.find(m=>m.id===node.modelId);if(model?.summary?.dtypes?.length)card.append(el('span',model.summary.dtypes.slice(0,3).join(' / ')));
    if(node.modelId){const button=el('button','Inspect model');button.type='button';button.onclick=()=>options.onSelectModel?.(node.modelId);button.setAttribute('aria-label',`Inspect ${node.label}`);card.append(button);}
    cards.set(node.key,card);return card;}
  for(const [stage,label]of data.stages){const column=el('section',null,'relationship-stage');column.dataset.stage=stage;const stageNodes=data.nodes.filter(n=>n.stage===stage);column.append(el('h3',`${label} (${stageNodes.length})`));
    if(stageNodes.length>20){const groups=new Map();for(const n of stageNodes){const rows=groups.get(n.publisher)||[];rows.push(n);groups.set(n.publisher,rows);}for(const[publisher,rows]of groups){const group=el('details',null,'relationship-publisher');group.append(el('summary',`${publisher} · ${rows.length} artifacts`),...rows.map(modelCard));group.addEventListener('toggle',()=>scheduleLines());column.append(group);}}
    else column.append(...stageNodes.map(modelCard));board.append(column);}
  scroll.append(board);content.append(scroll,detail);root.append(content);
  const choices=el('div',null,'relationship-choices');choices.setAttribute('aria-label','Choose a relationship to inspect');
  const buttons=new Map();let selected=null;
  for(const edge of data.edges){const a=nodes.get(edge.from),b=nodes.get(edge.to),short=n=>n.label.split('/').at(-1);const label=edge.kind==='arithmetic'?edge.label:edge.kind==='structure'?`${percent(edge.score)} structural similarity`:'Publisher-declared relationship';
    const button=el('button',`${short(a)} ${edge.kind==='structure'?'↔':'→'} ${short(b)} · ${label}`,'relationship-edge-choice');button.type='button';button.dataset.kind=edge.kind;button.dataset.tone=edge.tone||'';button.dataset.edgeKey=edge.key;button.setAttribute('aria-pressed','false');button.onclick=()=>select(edge.key);buttons.set(edge.key,button);choices.append(button);}
  root.append(choices);
  function select(key,{focus=false,reveal=true}={}){const edge=data.edges.find(e=>e.key===key);if(!edge)return false;selected=key;if(reveal)for(const id of [edge.from,edge.to]){const group=cards.get(id)?.closest("details");if(group)group.open=true;}buttons.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===key)));for(const [id,card]of cards)card.dataset.selected=String(id===edge.from||id===edge.to);renderDetail(edge);scheduleLines();if(focus)detail.focus({preventScroll:true});return true;}
  function renderDetail(edge){const a=nodes.get(edge.from),b=nodes.get(edge.to);detail.replaceChildren(el('h3',edge.kind==='arithmetic'?'Recorded arithmetic comparisons':edge.kind==='structure'?'Structure comparison':'Publisher declaration'),el('p',`${a.label} ${edge.kind==='structure'?'↔':'→'} ${b.label}`,'relationship-endpoints'));
    if(edge.kind==='arithmetic'){
      detail.append(el('p',edge.mixed?'These hypotheses produce different outcomes. A successful row does not override a failed row or establish the converter’s historical settings.':'The result applies to the recorded procedure and coverage.','note'));
      const table=el('table'),head=el('thead'),tr=el('tr');for(const v of ['Hypothesis','Paired tensors','Result and remaining evidence'])tr.append(el('th',v));head.append(tr);const body=el('tbody');
      for(const pair of edge.receipts){const totals=receiptTotals(pair),row=el('tr'),method=el('td',HYPOTHESIS_LABELS[pair.method]||pair.method),count=el('td',`${totals.matched}/${totals.total} agree`),outcome=el('td',receiptOutcome(pair));count.append(el('small',`${BigInt(pair.compared_values||0).toLocaleString('en-US')} values · ${totals.outOfBound} out of bound · ${totals.unassessed} candidate tensors unassessed`));
        count.append(el('small',totals.unmatchedReference==null?'Reference coverage: see full receipt':`${totals.unmatchedReference} unmatched reference tensors`));
        const download=el('a','Full receipt ↗');download.href=receiptUrl(pair);method.append(download);row.append(method,count,outcome);body.append(row);}
      table.append(head,body);const wrap=el('div',null,'relationship-receipts');wrap.append(table);detail.append(wrap,el('p','Read code agreement and reference coverage separately. Release approval depends on your policy.','note'));
    }else if(edge.kind==='structure'){detail.append(el('strong',`${percent(edge.score)} · ${edge.metric}`),el('p',`Query coverage ${percent(edge.queryCoverage)} · candidate coverage ${percent(edge.candidateCoverage)}.`),el('p','This is candidate retrieval from recorded structure. It does not compare weight values or identify a parent.','note'));}
    else {detail.append(el('p',`Declared relation: ${edge.relation||'base model'}. Observed ${edge.observed?.slice(0,10)||'date not recorded'}.`),el('p','The parent is a repository-level declaration; its revision and artifact are unspecified. This statement is not a weight-level verification.','note'));if(edge.source){const a=el('a','Open declaration source ↗');a.href=edge.source;detail.append(a);}}
    const binding=el('details',null,'relationship-binding');binding.append(el('summary','Artifact identities'));for(const n of [a,b])binding.append(el('p',n.label),el('code',n.sha256||'No artifact digest in this declaration'));detail.append(binding);
  }
  let frame=null;
  function scheduleLines(){if(frame!=null)return;frame=requestAnimationFrame(()=>{frame=null;drawLines();});}
  function drawLines(){svg.replaceChildren();const rect=board.getBoundingClientRect();svg.setAttribute('viewBox',`0 0 ${rect.width} ${rect.height}`);svg.setAttribute('width',rect.width);svg.setAttribute('height',rect.height);
    for(const edge of data.edges){const ac=cards.get(edge.from),bc=cards.get(edge.to);if(!ac?.getClientRects().length||!bc?.getClientRects().length)continue;const a=ac.getBoundingClientRect(),b=bc.getBoundingClientRect(),forward=a.x<b.x,x1=(forward?a.right:a.left)-rect.left,x2=(forward?b.left:b.right)-rect.left,y1=a.top+a.height/2-rect.top,y2=b.top+b.height/2-rect.top;
      const siblings=data.edges.filter(e=>e.from===edge.from&&e.to===edge.to),offset=(siblings.indexOf(edge)-(siblings.length-1)/2)*20;
      const path=document.createElementNS(svg.namespaceURI,'path');path.setAttribute('d',`M${x1},${y1+offset} C${(x1+x2)/2},${y1+offset} ${(x1+x2)/2},${y2+offset} ${x2},${y2+offset}`);if(edge.kind==='structure')path.style.strokeWidth=String(1+4*Math.max(0,Math.min(100,edge.score))/100);path.dataset.kind=edge.kind;path.dataset.tone=edge.tone||'';path.dataset.selected=String(selected===edge.key);path.addEventListener('click',()=>select(edge.key,{focus:true}));svg.append(path);
    }}
  const observer=new ResizeObserver(scheduleLines);observer.observe(board);scheduleLines();
  if(data.edges.length)select(data.edges[0].key,{reveal:false});else detail.append(el('p','No relationship is recorded for this artifact.'));
  return {destroy(){observer.disconnect();if(frame!=null)cancelAnimationFrame(frame);},selectPair(a,b){const key=data.edges.find(e=>e.kind==='arithmetic'&&((e.from===a&&e.to===b)||(e.from===b&&e.to===a)))?.key;return key?select(key,{focus:true}):false;}};
}
