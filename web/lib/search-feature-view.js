import {observedGraphDifferences,neighborhoodVariants,summarizeOutputRanges} from './search-graph-observations.js';
import {groupFeatureRows, featureDifferenceSummary} from './search-feature-groups.js';
const el=(tag,copy,cls)=>{const n=document.createElement(tag);if(copy!=null)n.textContent=copy;if(cls)n.className=cls;return n;};
export function renderSearchFeatures(root,data){
 root.replaceChildren();delete root.dataset.similarity;delete root.dataset.basis;
 if(!data||!data.query_features||!data.candidate_features){root.append(el('p','This input has no graph features for this metric. Tensor-name comparison is available below.'));return;}
 root.dataset.similarity=String(data.similarity);root.dataset.basis=data.basis;
 root.append(el('h3','What contributes to this score?'),el('p',`${data.matched_features} shared neighborhood features, from ${data.query_features} query and ${data.candidate_features} candidate features. The score weights patterns by their rarity in this catalog.`));
 const groups=new Map(data.rows.map(r=>[r.key,r])),detail=el('p','Select a pattern to locate its occurrences.','feature-selection');detail.setAttribute('role','status');
 const buttons=[];
 const select=group=>{
  const keys=new Set(group.keys);
  for(const item of buttons)item.setAttribute('aria-pressed',String(item.dataset.keys.split(' ').some(key=>keys.has(key))));
  detail.textContent=`${group.label}: ${group.query} query locations and ${group.candidate} candidate locations. Matching occurrences are highlighted below; repeated neighborhoods do not identify unique block pairs.`;
 };
 const observed=observedGraphDifferences(data);
 if(observed.length){
  root.append(el('h4','Recorded design differences'));
  const table=el('table'),head=el('tr');for(const title of ['Operator / attribute','Query','Candidate'])head.append(el('th',title));const thead=el('thead');thead.append(head);table.append(thead);const body=el('tbody');
  const geometry=observed.filter(r=>!['output resolution','output code range'].includes(r.field));
  // New attribute values explain more than an imbalance of otherwise equal operators.
  geometry.sort((a,b)=>Number(newValues(b))-Number(newValues(a)));
  const kernel=geometry.find(r=>r.field==='kernel'&&newValues(r));
  if(kernel){const q=kernel.query.map(([v])=>v),c=kernel.candidate.map(([v])=>v);root.append(el('p',`${kernel.op} kernels differ: query ${q.join(' and ')}, candidate ${c.join(' and ')}.`,'feature-design-summary'));}
  for(const row of geometry.slice(0,4)){
   const tr=el('tr');tr.append(el('th',`${row.op} · ${row.field}`),el('td',inventoryText(row.query)),el('td',inventoryText(row.candidate)));body.append(tr);
  }
  table.append(body);const wrap=el('div',null,'table-wrap feature-design-differences');wrap.append(table);root.append(wrap);
  root.append(el('p',data.basis==='family'?'These attributes come from the recorded graph. Format-normalized scoring compares operator neighborhoods; it does not use kernels or activations.':'These are recorded attributes; the selected retrieval metric may omit some of them.','note'));
  if([...data.query,...data.candidate].some(n=>n.properties?.some(p=>p.field==='fused_activation field'))){
   root.append(el('p','fused_activation is a serialized TFLite field. NONE means no fused activation is named in that field; it does not establish the absence of activation constraints.','note'));
  }
  const ranges=observed.filter(r=>r.field==='output code range');
  if(ranges.length){const detail=el('details',null,'feature-quantization-ranges');detail.append(el('summary','Compare output quantization ranges'));
   detail.append(el('p','Dequantized code endpoints: scale × (code − zero_point). These finite storage ranges may constrain outputs, but a range near [0, 6] alone does not prove ReLU6 equivalence or the converter’s intent.','note'));
   for(const row of ranges){
    const group=el('section');group.append(el('h5',row.op));
    for(const side of ['query','candidate']){
     const {counts:c,ranges:list}=summarizeOutputRanges(data[side],row.op),label=side==='query'?'Query':'Candidate';
     group.append(el('p',`${label}: zero lower bound ${c.zero} · signed (crosses zero) ${c.signed} · other ${c.other}${c.missing?' · no usable range '+c.missing:''}.`));
     if(list.length){const raw=el('details');raw.append(el('summary',`${label}: show ${list.length} recorded output ranges`));const ul=el('ul');
      for(const p of list)ul.append(el('li',`Operator #${p.operator}: ${p.value} · ${p.source}`));raw.append(ul);group.append(raw);}
    }
    detail.append(group);
   }
   root.append(detail);
  }
  const resolutions=observed.filter(r=>r.field==='output resolution');
  if(resolutions.length){const detail=el('details',null,'feature-resolutions');detail.append(el('summary','Compare operator counts by output resolution'));
   for(const row of resolutions)detail.append(el('p',`${row.op} — Query: ${inventoryText(row.query)}. Candidate: ${inventoryText(row.candidate)}.`));
   detail.append(el('p','Counts describe serialized operators at each recorded resolution, not inferred stage or block repetitions.','note'));root.append(detail);
  }
 }
 const radius=Math.max(0,...data.rows.map(r=>r.radius));
 const differences=groupFeatureRows(data.rows.filter(r=>r.radius===radius)).filter(g=>g.query_excess||g.candidate_excess);
 root.append(el('h4','Neighborhood differences'),el('p',featureDifferenceSummary(differences,radius),'feature-difference-summary'));
 const differencesList=el('div',null,'feature-differences'),more=el('details');
 more.append(el('summary',`Show ${Math.max(0,differences.length-6)} more neighborhood labels`));
 for(const [i,g] of differences.entries()){
  const container=el('div',null,'feature-difference'),b=el('button',null);b.type='button';b.dataset.keys=g.keys.join(' ');b.setAttribute('aria-pressed','false');b.setAttribute('aria-expanded','false');
  const panel=el('div',null,'feature-variant-detail');panel.hidden=true;panel.id=`${root.id||'searchFeatures'}-variant-${i}`;b.setAttribute('aria-controls',panel.id);
  b.append(el('strong',g.label),el('span',`Query ${g.query} · candidate ${g.candidate}`),el('small','Show recorded variants and locations'));
  b.onclick=()=>{select(g);panel.hidden=!panel.hidden;b.setAttribute('aria-expanded',String(!panel.hidden));b.querySelector('small').textContent=panel.hidden?'Show recorded variants and locations':'Hide recorded variants and locations';
   if(!panel.childNodes.length){
    const variants=neighborhoodVariants(g,data);
    for(const v of variants){const row=el('div',null,'feature-variant');row.append(el('p',v.description));
     const ids=values=>values.length?values.map(id=>'#'+id).join(', '):'none';
     row.append(el('small',`Query ${v.query.length}: ${ids(v.query)} · Candidate ${v.candidate.length}: ${ids(v.candidate)}`));panel.append(row);
    }
    panel.append(el('p','Variants group the displayed one-hop attributes. Matching and score contributions still use the full neighborhood features.','note'));
   }
  };buttons.push(b);container.append(b,panel);(i<6?differencesList:more).append(container);
 }
 if(differences.length>6)differencesList.append(more);
 root.append(differencesList,detail);
 const disclosure=el('details',null,'feature-occurrences');disclosure.append(el('summary','Browse operator neighborhoods (repeated runs grouped)'));
 const strips=el('div',null,'feature-strips');
 for(const side of ['query','candidate']){
  const line=el('div',null,'feature-strip'),band=el('div',null,'feature-band');line.append(el('strong',side==='query'?'Query':'Candidate'));
  for(const run of featureRuns(data[side])){
   const op=run[0],feature=op.features.map(k=>groups.get(k)).sort((a,b)=>b.radius-a.radius)[0];
   const balanced=feature.query.length===feature.candidate.length;
   const b=el('button',null,'feature-op');b.type='button';b.dataset.shared=String(feature.matched>0);b.dataset.difference=String(!balanced);b.dataset.radius=String(feature.radius);
   b.title=`${run.map(o=>'#'+o.id).join(', ')} ${op.op} · radius ${feature.radius}: query ${feature.query.length}, candidate ${feature.candidate.length}`;
   b.setAttribute('aria-label',b.title);b.setAttribute('aria-pressed','false');b.dataset.keys=op.features.join(' ');
   b.append(el('strong',`${op.op}${run.length>1?' ×'+run.length:''}`),el('small',`#${op.id}${run.length>1?'–#'+run.at(-1).id:''} · ${balanced?'shared':feature.matched?'count differs':'no counterpart'}`));
   b.onclick=()=>select(groupFeatureRows([feature])[0]);buttons.push(b);band.append(b);
  }
  line.append(band);strips.append(line);
 }
 disclosure.append(strips,el('p','Outlined cards mark differing radius-'+radius+' feature counts. Runs preserve recorded order and operator IDs; they do not establish stage alignment or ancestry.','note'));root.append(disclosure);
 const table=el('table'),head=el('tr');for(const title of ['Neighborhood pattern','Radius','Query / candidate','Counted matches','Score contribution'])head.append(el('th',title));const thead=el('thead');thead.append(head);table.append(thead);const body=el('tbody');
 for(const row of groupFeatureRows(data.rows.filter(r=>r.matched>0)).sort((a,b)=>b.score_points-a.score_points).slice(0,12)){const tr=el('tr');for(const value of [row.label,row.radius,`${row.query} / ${row.candidate}`,row.matched,`${row.score_points.toFixed(2)} points`])tr.append(el('td',String(value)));body.append(tr);}
 table.append(body);const wrap=el('div',null,'table-wrap');wrap.append(table);root.append(wrap,el('p',`Showing the 12 largest label-group contributions. Equal labels combine distinct patterns for display; matching still uses exact features. All ${data.rows.length} distinct feature groups are retained in the downloadable comparison. Features at radii 0–2 overlap; their counts are not counts of unique operators.`,'note'));
}

// Group only consecutive operators with the same label and full feature signature.
export function featureRuns(operators){
 const runs=[];
 for(const op of operators){const run=runs.at(-1),previous=run?.[0];if(previous&&previous.op===op.op&&previous.features.length===op.features.length&&previous.features.every((key,i)=>key===op.features[i]))run.push(op);else runs.push([op]);}
 return runs;
}

function inventoryText(values){return values.length?values.map(([value,count])=>`${value} (${count} ${count===1?'operator':'operators'})`).join(', '):'Not recorded';}
function newValues(row){const q=new Set(row.query.map(([v])=>v)),c=new Set(row.candidate.map(([v])=>v));return q.size&&c.size&&([...q].some(v=>!c.has(v))||[...c].some(v=>!q.has(v)));}
