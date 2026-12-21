import {overviewResolutionGroups} from './overview-resolution.js';
import {operatorFamily} from './operator-family.js';
// A readable projection of existing IR operators; no inferred stages or new edges.
export function renderNodeOverview(root, graph, reviews, selected, label, select, format) {
  root.classList.add('nv-overview');
  const note=document.createElement('p');
  note.textContent='Rows follow changes in recorded output resolution where the operator layout is known; otherwise they show full shapes. Cards preserve recorded order, not inferred architecture blocks. Merge labels list recorded input producers. Select a card for its connections; HIGH badges mark localized findings.';
  const list=document.createElement('div');list.className='nv-overview-stages';list.setAttribute('role','group');list.setAttribute('aria-label','All graph operators');
  const incoming=new Map();for(const edge of graph.edges||[]){if(!incoming.has(edge.to))incoming.set(edge.to,new Set());incoming.get(edge.to).add(edge.from);}
  function appendOperators(parent, nodes){
  for(const {op} of nodes){
    const card=document.createElement('button');card.type='button';card.className='nv-node nv-overview-op';card.dataset.opIndex=String(op.index);card.dataset.opFamily=operatorFamily(op.name);card.setAttribute('aria-pressed',String(op.index===selected));
    const id=document.createElement('small'),name=document.createElement('strong'),meta=document.createElement('span');id.textContent=`#${op.index}`;name.textContent=String(op.name||'UNKNOWN').replaceAll('_',' ');meta.textContent=label(op);card.append(id,name,meta);
    const producers=[...(incoming.get(op.index)||[])];if(producers.length>1){const merge=document.createElement('small');merge.className='nv-overview-merge';merge.textContent='Inputs from '+producers.map(i=>'#'+i).join(' + ');card.append(merge);}
    const findings=reviews.ops.get(op.index)||[];
    if(findings.length){const marker=document.createElement('span');marker.className='nv-overview-high';marker.textContent='HIGH';marker.title=findings.join('; ');card.append(marker);card.dataset.highReview=String(findings.length);}
    card.title=`#${op.index} ${op.name}: ${label(op)}${findings.length?' · '+findings.join('; '):''}`;
    card.onclick=()=>select(op.index);parent.append(card);
  }
  }
  function appendGroups(parent,nodes){
   for(const group of overviewResolutionGroups({...graph,nodes},format)){
    const section=document.createElement('section'),heading=document.createElement('h4'),grid=document.createElement('div');
    section.className='nv-resolution-group';section.dataset.resolution=group.key;
    heading.textContent=`${group.title} · #${group.nodes[0].op.index}–#${group.nodes.at(-1).op.index}${group.layout?' · '+group.layout:''}`;
    grid.className='nv-overview-grid';appendOperators(grid,group.nodes);section.append(heading,grid);parent.append(section);
   }
  }
  if(graph.nodes.length<=240)appendGroups(list,graph.nodes);
  else {
    list.className='nv-overview-ranges';
    for(let start=0;start<graph.nodes.length;start+=120){
      const nodes=graph.nodes.slice(start,start+120),range=document.createElement('details'),summary=document.createElement('summary');
      const high=nodes.filter(({op})=>reviews.ops.has(op.index)).length;
      summary.textContent=`Operators #${nodes[0].op.index}–#${nodes.at(-1).op.index} · ${nodes.length} operators${high?` · ${high} with HIGH findings`:''}`;
      range.append(summary);let populated=false;range.addEventListener('toggle',()=>{if(range.open&&!populated){appendGroups(range,nodes);populated=true;}});list.append(range);
    }
  }
  root.replaceChildren(note,list);
}
