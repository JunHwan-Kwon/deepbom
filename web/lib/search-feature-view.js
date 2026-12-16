const el=(tag,copy,cls)=>{const n=document.createElement(tag);if(copy!=null)n.textContent=copy;if(cls)n.className=cls;return n;};
export function renderSearchFeatures(root,data){
 root.replaceChildren();delete root.dataset.similarity;delete root.dataset.basis;
 if(!data){root.append(el('p','This input has no graph features for this metric. Tensor-name comparison is available below.'));return;}
 root.dataset.similarity=String(data.similarity);root.dataset.basis=data.basis;
 root.append(el('h3','What contributes to this score?'),el('p',`${data.matched_features} shared neighborhood features, from ${data.query_features} query and ${data.candidate_features} candidate features. The score weights patterns by their rarity in this catalog.`));
 const groups=new Map(data.rows.map(r=>[r.key,r])),strips=el('div',null,'feature-strips'),detail=el('p','Select a segment to locate all occurrences of the same feature in both models.','feature-selection');detail.setAttribute('role','status');
 const buttons=[];
 for(const side of ['query','candidate']){
  const line=el('div',null,'feature-strip'),band=el('div',null,'feature-band');line.append(el('strong',side==='query'?'Query':'Candidate'));
  for(const op of data[side]){
   const shared=op.features.map(k=>groups.get(k)).filter(r=>r.matched>0).sort((a,b)=>b.radius-a.radius),feature=shared[0]||groups.get(op.features.at(-1));
   const b=el('button',null,'feature-op');b.type='button';b.dataset.shared=String(shared.length>0);b.dataset.radius=String(feature.radius);b.title=`#${op.id} ${op.op} · ${shared.length}/${op.features.length} neighborhood types also present in the other graph`;
   b.setAttribute('aria-label',b.title);b.setAttribute('aria-pressed','false');b.dataset.keys=op.features.join(' ');b.append(el('span',op.op));
   b.onclick=()=>{for(const item of buttons)item.setAttribute('aria-pressed',String(item.dataset.keys.split(' ').includes(feature.key)));detail.textContent=`${feature.label} · radius ${feature.radius}. Query: ${feature.query.length} occurrences; candidate: ${feature.candidate.length}; ${feature.matched} counted matches. Repeated occurrences are not uniquely paired.`;};
   buttons.push(b);band.append(b);
  }
  line.append(band);strips.append(line);
 }
 root.append(strips,el('p','Teal: this neighborhood type occurs in both graphs. Gray: no shared type. Segments follow recorded operator order; they do not establish stage alignment or ancestry.','note'),detail);
 const table=el('table'),head=el('tr');for(const title of ['Neighborhood pattern','Radius','Query / candidate','Counted matches','Score contribution'])head.append(el('th',title));const thead=el('thead');thead.append(head);table.append(thead);const body=el('tbody');
 for(const row of data.rows.filter(r=>r.matched>0).slice(0,12)){const tr=el('tr');for(const value of [row.label,row.radius,`${row.query.length} / ${row.candidate.length}`,row.matched,`${row.score_points.toFixed(2)} points`])tr.append(el('td',String(value)));body.append(tr);}
 table.append(body);const wrap=el('div',null,'table-wrap');wrap.append(table);root.append(wrap,el('p',`Showing the 12 largest contributions. All ${data.rows.length} distinct feature groups are retained in the downloadable comparison. Features at radii 0–2 overlap; their counts are not counts of unique operators.`,'note'));
}
