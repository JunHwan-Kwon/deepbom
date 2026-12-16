// A readable projection of existing IR operators; no inferred stages or new edges.
export function renderNodeOverview(root, graph, reviews, selected, label, select) {
  root.classList.add('nv-overview');
  const note=document.createElement('p');
  note.textContent='Operators in recorded order. Select a card to inspect its tensor connections. HIGH markers identify localized findings; this view does not infer execution order or architecture blocks.';
  const list=document.createElement('div');list.className='nv-overview-grid';list.setAttribute('role','group');list.setAttribute('aria-label','All graph operators');
  function appendOperators(parent, nodes){
  for(const {op} of nodes){
    const card=document.createElement('button');card.type='button';card.className='nv-node nv-overview-op';card.dataset.opIndex=String(op.index);card.setAttribute('aria-pressed',String(op.index===selected));
    const id=document.createElement('small'),name=document.createElement('strong'),meta=document.createElement('span');id.textContent=`#${op.index}`;name.textContent=String(op.name||'UNKNOWN').replaceAll('_',' ');meta.textContent=label(op);card.append(id,name,meta);
    const findings=reviews.ops.get(op.index)||[];
    if(findings.length){const marker=document.createElement('span');marker.className='nv-overview-high';marker.textContent='HIGH';marker.title=findings.join('; ');card.append(marker);card.dataset.highReview=String(findings.length);}
    card.title=`#${op.index} ${op.name}: ${label(op)}${findings.length?' · '+findings.join('; '):''}`;
    card.onclick=()=>select(op.index);parent.append(card);
  }
  }
  if(graph.nodes.length<=240)appendOperators(list,graph.nodes);
  else {
    list.className='nv-overview-ranges';
    for(let start=0;start<graph.nodes.length;start+=120){
      const nodes=graph.nodes.slice(start,start+120),range=document.createElement('details'),summary=document.createElement('summary');
      const high=nodes.filter(({op})=>reviews.ops.has(op.index)).length;
      summary.textContent=`Operators #${nodes[0].op.index}–#${nodes.at(-1).op.index} · ${nodes.length} operators${high?` · ${high} with HIGH findings`:''}`;
      range.append(summary);let populated=false;range.addEventListener('toggle',()=>{if(range.open&&!populated){const grid=document.createElement('div');grid.className='nv-overview-grid';appendOperators(grid,nodes);range.append(grid);populated=true;}});list.append(range);
    }
  }
  root.replaceChildren(note,list);
}
