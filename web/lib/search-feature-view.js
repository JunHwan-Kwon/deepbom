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
  detail.textContent=`${group.label} · radius ${group.radius}. Query: ${group.query} occurrences; candidate: ${group.candidate}; ${group.matched} counted matches across ${group.keys.length} distinct patterns. ${group.query_excess} excess query and ${group.candidate_excess} excess candidate occurrences. Repeated occurrences are not uniquely paired.`;
 };
 const radius=Math.max(0,...data.rows.map(r=>r.radius));
 const differences=groupFeatureRows(data.rows.filter(r=>r.radius===radius)).filter(g=>g.query_excess||g.candidate_excess);
 root.append(el('h4','Neighborhood differences'),el('p',featureDifferenceSummary(differences,radius),'feature-difference-summary'));
 const differencesList=el('div',null,'feature-differences'),more=el('details');
 more.append(el('summary',`Show ${Math.max(0,differences.length-6)} more neighborhood labels`));
 for(const [i,g] of differences.entries()){
  const b=el('button',null);b.type='button';b.dataset.keys=g.keys.join(' ');b.setAttribute('aria-pressed','false');
  b.append(el('strong',g.label),el('span',`Query ${g.query} · candidate ${g.candidate} · ${g.keys.length} distinct ${g.keys.length===1?'pattern':'patterns'}`));
  if(g.query_excess&&g.candidate_excess)b.append(el('small',`Different variants on both sides: +${g.query_excess} query / +${g.candidate_excess} candidate`));
  b.onclick=()=>select(g);buttons.push(b);(i<6?differencesList:more).append(b);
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
