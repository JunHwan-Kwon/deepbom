import {modelOrbit} from './model-atlas-orbit.js';
import {radialAtlasLayout} from './model-atlas.js';
import {modelPagePath} from './model-presentation.js';

const el=(tag,copy,cls)=>{const n=document.createElement(tag);if(copy!=null)n.textContent=copy;if(cls)n.className=cls;return n;};
const svgEl=(tag,attrs={},copy)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,String(v));if(copy!=null)n.textContent=copy;return n;};
const pos=(angle,radius=236)=>[350+Math.cos(angle)*radius,350+Math.sin(angle)*radius];
const PAGE_SIZE=8;
const pct=value=>Number.isFinite(value)?value.toFixed(1)+'%':'Not assessed';
const short=value=>value.split('/').at(-1);
const clip=(s,n)=>s.length>n?s.slice(0,n-1)+'…':s;
const button=(label,action,cls)=>{const b=el('button',label,cls);b.type='button';b.onclick=action;return b;};
const arc=(start,end,radius)=>{const a=pos(start,radius),b=pos(end,radius);return `M${a} A${radius} ${radius} 0 ${end-start>Math.PI?1:0} 1 ${b}`;};

/** Shared catalog, lineage and component explorer. */
export function mountModelAtlas(root,{atlas,request,onQuery,onCompare,onSelect=()=>{},onEvidence=null,inspectionSummary=null,searchRecords=null,onSearch=()=>{}}) {
  const layout=radialAtlasLayout(atlas),nodes=new Map(layout.nodes.map(n=>[n.id,n])),compactMedia=matchMedia('(max-width:600px)');
  let selected=null,detail=null,view='models',groupFilter='',term='',serial=0,componentSerial=0,
    component=null,componentPage=0,shared=[],disposed=false;
  root.replaceChildren();root.className='model-atlas';
  const top=el('div',null,'atlas-toolbar'),searchLabel=el('label','Find in the map'),search=el('input');
  search.type='search';search.placeholder='Model name or architecture';search.setAttribute('aria-label','Find a model in the atlas');searchLabel.append(search);
  const modes=el('div',null,'atlas-modes');modes.setAttribute('role','group');modes.setAttribute('aria-label','Atlas view');
  const modelMode=button('Models',()=>setView('models')),insideMode=button('Inside model',()=>setView('inside'));
  const lineageMode=button('Lineage',()=>setView('lineage'));
  insideMode.disabled=lineageMode.disabled=true;modes.append(modelMode,lineageMode,insideMode);top.append(searchLabel,modes);root.append(top);
  const groups=el('div',null,'atlas-filters');groups.setAttribute('role','group');groups.setAttribute('aria-label','Model groups');
  const declarations=()=>atlas.declarations.filter(d=>d.child===selected||d.parents.includes(selected));
  const filters=new Map(),groupSelect=el('select');groupSelect.className='atlas-group-select';groupSelect.setAttribute('aria-label','Filter atlas model group');
  for(const g of [{id:'',label:'All',count:atlas.nodes.length},...atlas.groups]){
    groupSelect.add(new Option(`${g.label} · ${g.count}`,g.id));
    const b=button(`${g.label} ${g.count}`,()=>{groupFilter=g.id;render();});b.dataset.color=g.color||'slate';filters.set(g.id,b);groups.append(b);
  }
  groupSelect.onchange=()=>{groupFilter=groupSelect.value;render();};root.append(groupSelect,groups);
  const content=el('div',null,'atlas-content'),chart=el('div',null,'atlas-chart'),graphic=svgEl('svg',{viewBox:'0 0 700 700',role:'group','aria-label':'Model atlas. Arrow keys move between visible nodes; Enter selects.'}),panel=el('section',null,'atlas-panel');
  graphic.classList.add('atlas-svg');panel.setAttribute('aria-label','Selected model and its evidence');
  const board=el('div',null,'atlas-board'),orbitGraphic=svgEl('svg',{role:'group','aria-label':'Model relationships in a rotatable sphere. Drag horizontally or use rotation controls.'});orbitGraphic.classList.add('atlas-svg','atlas-orbit');
  const motion=button('Pause rotation',()=>orbit.toggle());motion.dataset.atlasMotion='';
  const activate=n=>{if(n.kind!=='model'&&!detail)return Promise.resolve();return Promise.resolve(n.kind==='model'?select(n.id):n.kind==='storage'?showStorage(n.id):selectComponent(detail.components.groups.find(g=>g.id===n.id))).then(()=>panel.querySelector('h3')?.focus({preventScroll:true}));};
  const orbit=modelOrbit(orbitGraphic,{activate,onMotion:running=>{motion.textContent=running?'Pause rotation':'Resume rotation';motion.setAttribute('aria-pressed',String(running));motion.disabled=matchMedia('(prefers-reduced-motion:reduce)').matches;}});
  const orbitKey=el('div',null,'atlas-orbit-key'),orbitControls=el('div',null,'atlas-orbit-controls');orbitControls.append(motion,button('↶ Rotate',()=>orbit.rotate(-.5)),button('Rotate ↷',()=>orbit.rotate(.5)),button('Reset view',()=>orbit.reset()),button('All models',()=>{serial++;componentSerial++;selected=detail=component=null;term='';search.value='';groupFilter='';onSelect(null);onSearch('');view='models';insideMode.disabled=lineageMode.disabled=true;delete root.dataset.selectedModel;render();}));chart.append(orbitGraphic,orbitKey,orbitControls,graphic,board);
  const caption=el('p',null,'atlas-caption');chart.append(caption);content.append(chart,panel);root.append(content);
  const live=el('p',null,'atlas-status');live.setAttribute('role','status');live.setAttribute('aria-live','polite');root.append(live);
  const legend=el('div',null,'atlas-legend');
  for(const [kind,label]of [['declared','Publisher-declared parent → child'],['arithmetic','Recorded weight comparison'],['structure','Similarity: faint 0% → strong 100%'],['containment','Within selected model']]){const n=el('span',label);n.dataset.kind=kind;legend.append(n);}
  root.append(legend);
  search.oninput=()=>{term=search.value.trim().toLowerCase();render();live.textContent=`${visibleNodes().length} models visible in the map.`;onSearch(search.value);};
  const color=id=>atlas.groups.find(g=>g.id===nodes.get(id)?.group)?.color||'slate';
  function strength(element,id,score){element.dataset.color=color(id);if(Number.isFinite(score)){element.style.setProperty('--strength',String(Math.max(0,Math.min(100,score))/100));element.dataset.score=score;}return element;}
  function setView(next){view=next;componentSerial++;component=null;render();if(detail)renderModelPanel();if(next!=='models'&&matchMedia('(max-width:1150px)').matches)(next==='inside'?orbitGraphic:board).scrollIntoView({block:'start'});}
  function visibleNodes(){const matches=term&&searchRecords?new Set(searchRecords(term).map(r=>r.id)):null;return layout.nodes.filter(n=>(!groupFilter||n.group===groupFilter)&&(!term||(matches?matches.has(n.id):term.split(/\s+/).every(word=>(n.label+' '+n.architecture.join(' ')).toLowerCase().includes(word)))));}
  function render(){
    const focused=graphic.contains(document.activeElement)?document.activeElement?.getAttribute('data-model-id'):null;
    modelMode.setAttribute('aria-pressed',String(view==='models'));lineageMode.setAttribute('aria-pressed',String(view==='lineage'));insideMode.setAttribute('aria-pressed',String(view==='inside'));
    for(const [id,b]of filters)b.setAttribute('aria-pressed',String(groupFilter===id));
    groups.hidden=view!=='models';groupSelect.hidden=view!=='models';groupSelect.value=groupFilter;searchLabel.hidden=view!=='models';
    legend.hidden=view==='inside';board.replaceChildren();board.hidden=view==='models';const focusedOrbit=detail&&view!=='lineage'&&!term&&!groupFilter;orbitGraphic.toggleAttribute('hidden',!focusedOrbit);orbitControls.hidden=!focusedOrbit;orbitKey.hidden=!focusedOrbit;graphic.toggleAttribute('hidden',view!=='models'||focusedOrbit);if(focusedOrbit)renderOrbit();else orbit.pause();
    graphic.replaceChildren();graphic.setAttribute('viewBox',compactMedia.matches?'70 70 560 560':'-170 -40 1040 780');
    root.dataset.compact=String(compactMedia.matches);graphic.dataset.selection=String(Boolean(selected));
    if(view==='inside'&&detail)renderInside();else if(view==='lineage'&&detail)renderLineage();else if(!focusedOrbit)renderMap();
    if(view==='models'&&(term||groupFilter))renderFiltered();else if(!selected)renderWelcome();
    if(focused){const node=[...graphic.querySelectorAll('[data-model-id]')].find(n=>n.getAttribute('data-model-id')===focused);node?.focus({preventScroll:true});}
  }
  function renderMap(){
    const visible=visibleNodes(),ids=new Set(visible.map(n=>n.id)),lines=svgEl('g',{'aria-hidden':'true'});graphic.append(lines);
    for(const g of layout.groups){
      const count=visible.filter(n=>n.group===g.id).length;
      lines.append(svgEl('path',{d:arc(g.start,g.end,254),class:'atlas-group-arc','data-color':g.color,opacity:count?1:.18}));
    }
    const connected=new Set();
    if(selected){
      const seen=new Set();
      for(const r of relationships()){
        const key=[r.from,r.to,r.kind].join('|');if(seen.has(key)||!ids.has(r.from)||!ids.has(r.to))continue;seen.add(key);
        const a=nodes.get(r.from),b=nodes.get(r.to);if(!a||!b)continue;connected.add(a.id);connected.add(b.id);
        const [ax,ay]=pos(a.angle),[bx,by]=pos(b.angle),length=Math.hypot(bx-ax,by-ay)||1;
        const offset={declared:-22,arithmetic:0,structure:22}[r.kind],direction=r.from<r.to?1:-1;
        const control=[350-(by-ay)/length*offset*direction,350+(bx-ax)/length*offset*direction];
        lines.append(strength(svgEl('path',{d:`M${ax},${ay} Q${control} ${bx},${by}`,class:'atlas-edge','data-kind':r.kind,'stroke-width':r.kind==='structure'?1+5*r.score/100:2}),r.from===selected?r.to:r.from,r.score));
      }
    }
    const focusable=[],labels=[];
    for(const n of layout.nodes){
      const isVisible=ids.has(n.id),[x,y]=pos(n.angle),g=atlas.groups.find(g=>g.id===n.group);
      const dot=svgEl('g',{transform:`translate(${x} ${y})`,class:'atlas-node','data-model-id':n.id,'data-color':g.color,'data-selected':String(n.id===selected),'data-linked':String(connected.has(n.id)),opacity:isVisible?1:.13});
      if(isVisible){dot.setAttribute('role','button');dot.setAttribute('tabindex',focusable.length===0?'0':'-1');dot.setAttribute('aria-label',`${n.label}, ${n.graph?'graph profile':'tensor profile'}`);dot.setAttribute('aria-pressed',String(n.id===selected));dot.onclick=()=>select(n.id);focusable.push(dot);}
      dot.append(svgEl('circle',{r:13,class:'atlas-hit'}),svgEl(n.graph?'rect':'circle',n.graph?{x:-4.5,y:-4.5,width:9,height:9,rx:2,class:'atlas-dot'}:{r:4.5,class:'atlas-dot'}),svgEl('title',{},n.label));
      const rank=(detail?.neighbors||[]).findIndex(peer=>peer.id===n.id);
      if(isVisible&&!compactMedia.matches)labels.push({node:dot,angle:n.angle,x,y,label:(rank>=0?`${pct(detail.neighbors[rank].score)} · `:'')+short(n.label)});
      else if(isVisible&&visible.length<=10){
        const right=Math.cos(n.angle)>=0;dot.append(svgEl('text',{x:right?12:-12,y:4,'text-anchor':right?'start':'end',class:'atlas-node-label'},clip(short(n.label),9)));
      }
      graphic.append(dot);
    }
    keyboard(focusable);outerLabels(labels);

    caption.textContent=`${visible.length}/${atlas.nodes.length} models · square: graph · circle: tensors. Color: model group. Distance is not similarity.`;
  }
  function outerLabels(rows){
    if(!rows.length)return;
    const gap=rows.length>16?19:54;
    const sides=[rows.filter(r=>Math.cos(r.angle)<0),rows.filter(r=>Math.cos(r.angle)>=0)];
    const height=Math.max(700,...sides.map(side=>side.length*gap));
    if(!compactMedia.matches)graphic.setAttribute('viewBox',`-170 ${310-height/2} 1040 ${height+80}`);
    for(const [side,items]of sides.entries()){
      items.sort((a,b)=>a.y-b.y);const low=350-height/2+8,high=350+height/2-8;
      let last=low-gap;
      for(const row of items){row.ly=Math.max(last+gap,row.y,low);last=row.ly;}
      last=high+gap;
      for(const row of [...items].reverse()){row.ly=Math.min(row.ly,last-gap,high);last=row.ly;}
      for(const row of items){
        const x=side?630:70,anchor=side?'start':'end',[ox,oy]=pos(row.angle,265);
        row.node.append(svgEl('path',{d:`M0,0 L${ox-row.x},${oy-row.y} L${x-row.x+(side?-8:8)},${row.ly-row.y}`,class:'atlas-label-link','aria-hidden':'true'}));
        const label=svgEl('g',{class:'atlas-label'}),lx=x-row.x,ly=row.ly-row.y;
        label.append(svgEl('rect',{x:lx-(side?0:224),y:ly-10,width:224,height:18,fill:'transparent','pointer-events':'all'}));
        const text=svgEl('text',{x:lx,y:ly+4,'text-anchor':anchor,class:'atlas-node-label'},clip(row.label,32));
        label.append(text);row.node.append(label);let limit=32;while(text.getComputedTextLength()>224&&limit>8)text.textContent=clip(row.label,--limit);label.append(svgEl('title',{},row.label));
      }
    }
  }
  function relationships(){
    const rows=[];
    for(const d of declarations()){
      if(d.child===selected)for(const parent of d.parents)rows.push({from:parent,to:selected,kind:'declared'});
      else if(d.parents.includes(selected))rows.push({from:selected,to:d.child,kind:'declared'});
    }
    for(const r of atlas.comparisons)if(r.from===selected||r.to===selected)rows.push({...r,kind:'arithmetic'});
    for(const n of detail?.neighbors||[])rows.push({from:selected,to:n.id,kind:'structure',score:n.score});
    return rows;
  }
  function renderOrbit(){
    const groupColor=g=>detail.components.kind==='graph'?({convolution:'blue',matrix:'violet',reduction:'amber',elementwise:'teal'}[g.family]||'slate'):color(selected);
    const groupLabel=g=>g.examples?.[0]?.op?g.examples[0].op.replace('DepthwiseConv','Depthwise')+' '+g.descriptor.split(' · ').slice(0,2).join(' ').replace('kernel ','').replace('stride ','s').replaceAll(' × ','×'):g.count+'× '+g.label.split('.').slice(-2).join('.');
    let rows,edges;
    if(view==='models'){
      edges=relationships();const ids=[...new Set([selected,...edges.flatMap(e=>[e.from,e.to])])].slice(0,11);edges=edges.filter(e=>ids.includes(e.from)&&ids.includes(e.to));
      rows=ids.map(id=>{const score=detail.neighbors.find(n=>n.id===id)?.score;return {id,kind:'model',label:(id===selected?'Selected · ':Number.isFinite(score)?pct(score)+' · ':'')+short(nodes.get(id).label),color:color(id),strength:(score??50)/100,selected:id===selected};});
    }else{
      const parts=component?[component]:detail.components.groups.slice(componentPage*PAGE_SIZE,(componentPage+1)*PAGE_SIZE),max=Math.max(...detail.components.groups.map(g=>g.count));
      rows=parts.map(g=>({id:g.id,kind:'component',label:g.count+'× '+(g.examples?.[0]?.op||g.label)+(detail.components.kind==='graph'?' · '+g.descriptor.split(' · ').slice(0,2).join(' / '):''),shortLabel:groupLabel(g),color:groupColor(g),strength:g.count/max,selected:g.id===component?.id}));
      rows.unshift({id:selected,kind:'model',label:short(nodes.get(selected).label),color:color(selected),selected:true});
      edges=parts.map(g=>({from:selected,to:g.id,kind:'containment',score:100*g.count/max}));
      if(component)for(const p of shared.slice(0,6)){rows.push({id:p.id,kind:'model',label:short(p.label)+' · '+(p.occurrences??p.matched),color:color(p.id),strength:p.coverage/100});edges.push({from:component.id,to:p.id,kind:'shared',score:p.coverage});}
    }
    const seen=new Set(),unique=detail.components.groups.filter(g=>{const key=(g.examples?.[0]?.op||g.label)+'|'+g.descriptor;if(seen.has(key))return false;seen.add(key);return true;});
    seen.clear();const parts=detail.components.kind==='graph'?unique.slice(0,6):unique.filter(g=>{const key=g.label.split('.')[0];if(seen.has(key))return false;seen.add(key);return true;}).slice(0,6);
    for(const g of unique)if(parts.length<6&&!parts.includes(g))parts.push(g);const max=Math.max(1,...parts.map(g=>g.count));
    const interior=view==='models'?parts.map(g=>({id:g.id,kind:'component',label:g.label+' · '+g.count+' '+g.unit,shortLabel:groupLabel(g),color:groupColor(g),strength:g.count/max})):[];
    const summary=detail.globe_summary;
    if(summary)for(const [type,count]of summary.dtypes.slice(0,3))interior.push({id:'storage:'+type,kind:'storage',label:type+' · '+count+' stored tensors',shortLabel:type+' ×'+count,color:'amber',strength:count/Math.max(1,summary.tensor_count)});
    for(const n of interior)edges.push({from:selected,to:n.id,kind:'containment',score:35});
    const keyRows=[...rows,...interior];orbitKey.replaceChildren();for(const [i,n]of keyRows.entries()){const b=button((n.selected?'● ':i+' · ')+n.label,()=>activate(n));b.dataset.color=n.color;orbitKey.append(b);}
    orbit.set(rows,edges,view+(component?'shared':''),{interior,anchorId:selected});
    caption.textContent=(component?'Links to outer models show shared feature coverage; overlapping patterns are not distinct architecture blocks. ':'Outer ring: models. Inside: representative structures and tensor storage. Thin inner links show containment. ')+'Spherical positions are a navigation layout, not learned weight embeddings.';
  }
  async function showStorage(id){
    const generation=++componentSerial,model=selected;await orbit.focus(id);if(!detail||disposed||model!==selected||generation!==componentSerial)return;heading();const s=detail.globe_summary;
    panel.append(button('← Model overview',renderModelPanel),el('h4',s.basis==='serialized_constants'?'Serialized constants':'Stored tensor records'),el('p',s.tensor_count.toLocaleString()+' records','atlas-storage-total'));
    if(s.selected_file_count>1)panel.append(el('p','Combined inventory across '+s.selected_file_count+' selected files; may include variants.','note'));
    for(const [type,count]of s.dtypes){const row=el('div',null,'atlas-storage-row');row.append(el('strong',type),el('span',count.toLocaleString()));panel.append(row);}
    panel.append(el('p',s.logical_bytes===null?'Payload size is not fully known.':BigInt(s.logical_bytes).toLocaleString()+' logical payload bytes.','note'),el('p',s.boundary,'note'));
  }
  function keyboard(items){
    for(const [i,node]of items.entries())node.onkeydown=e=>{
      if(e.key==='Enter'||e.key===' '){e.preventDefault();Promise.resolve(node.onclick()).then(()=>panel.querySelector('h3')?.focus({preventScroll:true}));return;}
      const next=e.key==='ArrowRight'||e.key==='ArrowDown'?(i+1)%items.length:e.key==='ArrowLeft'||e.key==='ArrowUp'?(i-1+items.length)%items.length:e.key==='Home'?0:e.key==='End'?items.length-1:null;
      if(next!==null){e.preventDefault();items.forEach((n,j)=>n.setAttribute('tabindex',j===next?'0':'-1'));items[next].focus();}
    };
  }
  function renderLineage(){
    const parents=atlas.declarations.filter(d=>d.child===selected),children=atlas.declarations.filter(d=>d.parents.includes(selected));
    board.append(el('h3','Publisher-declared model lineage'),el('p','Base → selected model → derivatives. Select a card to follow its declared connections.','note'));
    const tree=el('div',null,'atlas-tree');
    for(const [label,rows,parent]of [['Declared bases',parents,true],['Selected model',null,false],['Declared derivatives',children,false]]){
      const column=el('section');column.dataset.linked=String(rows===null?parents.length>0:!parent&&rows.length>0);column.append(el('h4',label));
      if(rows===null){const card=el('div',null,'atlas-tree-card');strength(card,selected);card.setAttribute('aria-current','true');card.append(el('strong',nodes.get(selected).label),el('small',nodes.get(selected).format.toUpperCase()));column.append(card);}
      else if(!rows.length)column.append(el('p','No declaration recorded in this catalog.','note'));
      else for(const d of rows){
        const ids=parent?d.parents:[d.child],name=parent?d.parent_repository:nodes.get(d.child).label,card=el('div',null,'atlas-tree-card');strength(card,ids[0]);
        const explore=async id=>{await select(id);if(selected===id&&detail)setView('lineage');};
        card.append(ids.length===1?button(name,()=>explore(ids[0])):el('strong',name),el('small',`Publisher relation: ${d.relation}`));
        if(parent)card.append(el('small',ids.length?'Parent file / revision unspecified':'Repository not indexed'));
        if(ids.length>1)for(const id of ids)card.append(button(`${nodes.get(id).format} · ${String(nodes.get(id).revision||'unrecorded').slice(0,12)}`,()=>explore(id)));
        if(/^https:\/\//.test(d.source||'')){const source=el('a','Declaration source ↗');source.href=d.source;card.append(source);}
        column.append(card);
      }
      tree.append(column);
    }
    board.append(tree);caption.textContent='Arrows follow publisher declarations, not verified history. A parent repository does not identify an exact parent file.';
  }
  function renderInside(){
    const parts=detail.components,all=parts.groups,rows=all.slice(componentPage*PAGE_SIZE,(componentPage+1)*PAGE_SIZE);
    board.append(el('h3',parts.kind==='graph'?'What repeats in this model?':'How are the stored weights organized?'));
    board.append(el('p',parts.kind==='graph'?`${parts.count} serialized operators · ${parts.retained} retained in the compute skeleton. Colors group operator types; compute patterns appear first.`:`${parts.count.toLocaleString()} stored tensors · ${all.length} groups from serialized names.`,'note'));
    if(!all.length)board.append(el('p','No internal structure groups are recorded for this artifact.','note'));
    if(parts.composition){const inventory=el('details');inventory.append(el('summary','Operator inventory after normalization'),el('p',parts.composition.map(([name,count])=>`${name} ×${count}`).join(' · ')));board.append(inventory);}
    const list=el('div',null,'atlas-component-list');
    for(const g of rows){
      const b=button(null,()=>selectComponent(g),'atlas-component');b.dataset.componentId=g.id;b.style.setProperty('--count',`${100*g.count/Math.max(...all.map(p=>p.count))}%`);b.setAttribute('aria-pressed',String(component?.id===g.id));
      b.dataset.color=parts.kind==='graph'?({convolution:'blue',matrix:'violet',reduction:'amber',elementwise:'teal',adapter:'slate'}[g.family]||'slate'):color(selected);
      const name=el('span');name.append(el('strong',g.label));if(g.descriptor)name.append(el('small',g.descriptor,'atlas-descriptor'));
      if(g.context&&all.some(other=>other.id!==g.id&&other.label===g.label&&other.descriptor===g.descriptor))name.append(el('small',g.context,'atlas-descriptor'));
      b.append(name,el('strong',`${g.count} ${g.unit}`));list.append(b);
    }
    const disclosure=el('details');disclosure.append(el('summary','Groups and recorded attributes'),list);disclosure.open=compactMedia.matches;board.append(disclosure);
    if(all.length>PAGE_SIZE){const nav=el('div',null,'atlas-actions'),prev=button('Previous groups',()=>pageComponents(-1)),next=button('Next groups',()=>pageComponents(1));prev.disabled=!componentPage;next.disabled=(componentPage+1)*PAGE_SIZE>=all.length;nav.append(prev,el('span',`${componentPage+1} / ${Math.ceil(all.length/PAGE_SIZE)}`),next);board.append(nav);}
    if(!detail)caption.textContent=parts.boundary;
  }
  function renderFiltered(){
    const rows=visibleNodes(),extra=term&&!groupFilter&&searchRecords?searchRecords(term).filter(r=>!nodes.has(r.id)):[],total=rows.length+extra.length;panel.replaceChildren(el('p','CATALOG FILTER','atlas-kicker'),el('h3',`${total} matching ${total===1?'model':'models'}`));
    if(!total)panel.append(el('p','Try a different model name or choose All groups.'));
    const results=el('div',null,'atlas-example-list');for(const n of rows.slice(0,12))results.append(button(n.label,()=>select(n.id)));panel.append(results);
    if(extra.length){panel.append(el('h4','Inspection records'),el('p','Inspection evidence available; structural profile not recorded.','note'));for(const n of extra.slice(0,12))panel.append(button(n.title,()=>onEvidence?.(n.id),'atlas-related'));}
    if(rows.length>12)panel.append(el('p','Narrow the search to see more results.','note'));
  }
  function renderWelcome(){
    panel.replaceChildren(el('p','EXPLORE THE CATALOG','atlas-kicker'),el('h3','Explore models and their evidence.'),el('p','Select a model to explore its declared bases, similar structures and shared parts.'));
    const examples=el('div',null,'atlas-example-list');
    for(const [label,term]of [['MobileNet · graph','google/tflite-mobilenet'],['Qwen · language + vision','Qwen/Qwen3.5-0.8B'],['Whisper · speech','openai/whisper-large']]){const model=atlas.nodes.find(n=>n.label.startsWith(term));if(model)examples.append(button(label,()=>select(model.id)));}
    panel.append(examples,el('p','Declarations describe claimed origin; shared structure alone does not establish origin.','note'));
  }
  async function select(id,{navigate=true}={}){
    if(!nodes.has(id)||disposed)return;
    if(navigate)onSelect(id);term='';search.value='';groupFilter='';
    const prior=Boolean(detail),settled=navigate?orbit.focus(id):Promise.resolve();
    const generation=++serial;componentSerial++;selected=id;detail=null;component=null;componentPage=0;view='models';insideMode.disabled=lineageMode.disabled=true;
    root.dataset.selectedModel=id;root.setAttribute('aria-busy','true');
    const node=nodes.get(id);panel.replaceChildren(el('p',node.format.toUpperCase(),'atlas-kicker'),el('h3',node.label),el('p','Loading model evidence…'));
    live.textContent=`Loading ${node.label}.`;if(!prior)render();
    try{
      const [result]=await Promise.all([request('atlas-model',{id}),settled]);if(disposed||generation!==serial)return;
      detail=result;lineageMode.disabled=false;insideMode.disabled=!detail.components.groups.length;renderModelPanel();render();if(navigate&&matchMedia('(max-width:850px)').matches)panel.scrollIntoView({block:'start'});live.textContent=`${node.label}: ${detail.neighbors.length} structural neighbors and ${detail.components.groups.length} internal groups available.`;
    }catch(error){if(generation===serial&&!disposed){panel.append(el('p','Profile unavailable. '+error.message),button('Retry model',()=>select(id)));live.textContent='Retry loading or choose another model.';}}
    finally{if(generation===serial&&!disposed)root.setAttribute('aria-busy','false');}
  }
  async function navigate(action){
    const controls=[...panel.querySelectorAll('button')];controls.forEach(b=>b.disabled=true);
    live.textContent='Opening the comparison…';
    try{await action();live.textContent='Comparison opened below the catalog.';}
    catch(error){live.textContent=error.message;}
    finally{controls.forEach(b=>b.disabled=false);}
  }
  function heading(){const n=nodes.get(selected),task=detail?.task_evidence?.[0];panel.replaceChildren(el('p',`${n.format.toUpperCase()} · ${n.tensors.toLocaleString()} tensors`,'atlas-kicker'),el('h3',n.label),el('p',task?`${task.declared_task||task.task} · ${task.basis==='declared'?'declared task':'inferred from recorded input/output shapes'}`:n.task?`${n.task} · declared task`:n.architecture.length?n.architecture.join(' / '):`${n.graph?'Graph':'Tensor'} inventory · task undeclared`,'note'));panel.querySelector('h3').tabIndex=-1;if(task?.basis==='inferred'){const why=el('details');why.append(el('summary','Why this task is inferred'),el('p',task.reason));panel.append(why);}}
  function renderModelPanel(){
    if(!detail)return;heading();
    if(view==='inside'){panel.append(el('h4',detail.components.label),el('p','Select a group to locate it and find shared structure.'));for(const [fact,count]of detail.components.design||[])panel.append(el('p',`${fact} · ${count} operator${count===1?'':'s'}`,'note'));return;}
    const actions=el('div',null,'atlas-actions');actions.append(button('Use as comparison query',()=>navigate(()=>onQuery(selected)),'primary'),button('Explore internal structure',()=>setView('inside')));
    const page=el('a','Model evidence ↗');page.href=modelPagePath(nodes.get(selected).label);actions.append(page);panel.append(actions);
    if(onEvidence){panel.append(el('p',inspectionSummary?.(selected)||'Recorded evidence','note'),button('Inspection & BOM',()=>onEvidence(selected)));}
    const declared=declarations();
    if(declared.length){panel.append(el('h4','Publisher-declared lineage'),el('p',declared.map(d=>d.child===selected?`${d.parent_repository} → this model`:`This model → ${nodes.get(d.child).label}`).join(' · '),'note'));if(view!=='lineage')panel.append(button('Explore lineage tree',()=>setView('lineage')));}
    const receipts=atlas.comparisons.filter(r=>r.from===selected||r.to===selected);if(receipts.length){panel.append(el('h4','Recorded weight comparisons'));const pairs=new Map();for(const r of receipts){const peer=r.from===selected?r.to:r.from;if(!pairs.has(peer))pairs.set(peer,[]);pairs.get(peer).push(r);}for(const [id,rows]of pairs)panel.append(button(`${short(nodes.get(id).label)} · ${rows.length} procedures`,()=>navigate(()=>onCompare(selected,id)),'atlas-related'));panel.append(el('p','Compare procedures, outcomes and coverage.','note'));}
    if(!declared.length&&!receipts.length)panel.append(el('p','No parent declaration or weight comparison recorded.','note'));
    panel.append(el('h4','Closest recorded structures'));
    if(!detail.neighbors.length)panel.append(el('p','No shared features under this metric in the indexed profiles.','note'));
    for(const [rank,n]of detail.neighbors.entries()){const b=button(null,()=>navigate(()=>onCompare(selected,n.id)),'atlas-related');b.append(el('span',String(rank+1).padStart(2,'0'),'atlas-neighbor-rank'),el('span',short(nodes.get(n.id).label)),el('strong',pct(n.score)));b.title=n.label;b.dataset.peerId=n.id;b.dataset.score=n.score;panel.append(strength(b,n.id,n.score));}
    panel.append(el('p',`${detail.basis==='skeleton'?'Width-independent compute skeleton':'Tensor names and shapes'} · color identifies the model group; stronger color means a higher score. Similarity is not ancestry.`,'note'));
  }
  function pageComponents(delta){componentSerial++;componentPage+=delta;component=null;render();renderModelPanel();}
  async function selectComponent(g){
    if(!g)return;const generation=++componentSerial,model=selected;await orbit.focus(g.id);if(disposed||generation!==componentSerial||model!==selected)return;
    component=g;shared=[];view='inside';render();heading();
    panel.append(button('← All internal groups',()=>{componentSerial++;component=null;renderModelPanel();render();}),el('h4',g.label),el('p',`${g.count} ${g.unit}`));
    const evidence=el('details');evidence.append(el('summary','Recorded locations and attributes'));
    if(g.locations)evidence.append(el('p',g.locations.map(id=>'#'+id).join(', ')));
    for(const example of g.examples){evidence.append(el('p',example.name?`${example.name} · [${example.shape.join(' × ')}] · ${example.dtype}`:`#${example.id} ${example.op}`));for(const p of example.properties||[])evidence.append(el('small',`${p.field}: ${p.value}`));}
    if(g.context)panel.append(el('p',g.context,'note'));
    panel.append(el('p',g.descriptor||detail.components.boundary,'note'),evidence,el('h4','Shared across models'));const peers=el('div',null,'atlas-shared');peers.textContent='Finding shared features…';panel.append(peers);panel.querySelector('h3').focus({preventScroll:true});if(matchMedia('(max-width:1150px)').matches)orbitGraphic.scrollIntoView({block:'start'});
    live.textContent=`Finding models that share ${g.label}.`;
    try{const result=await request('atlas-component',{id:model,component:g.id});if(disposed||generation!==componentSerial||model!==selected)return;
      shared=result.peers;renderOrbit();peers.replaceChildren();if(!result.peers.length)peers.append(el('p','No shared features in this catalog.'));
      for(const p of result.peers.slice(0,8)){const b=button(null,()=>select(p.id),'atlas-related');b.append(el('span',short(p.label)),el('strong',result.kind==='graph'?`${p.occurrences} occurrences`:`${p.matched}/${p.total} records`));peers.append(strength(b,p.id,p.coverage));}
      peers.append(el('p',`${result.peers.length} models share features. ${result.kind==='graph'?'Color: pattern-count coverage, not model similarity. Patterns may overlap.':'Color: group name/shape coverage, not weight equality or model similarity.'}`,'note'));
      live.textContent=`${result.peers.length} indexed models share this component’s features.`;
    }catch(error){if(generation===componentSerial&&!disposed)peers.replaceChildren(el('p','Component lookup failed. '+error.message),button('Retry component',()=>selectComponent(g)));}
  }
  compactMedia.addEventListener('change',render);
  render();
  return {select,filter(value){serial++;componentSerial++;selected=null;detail=null;component=null;view='models';insideMode.disabled=lineageMode.disabled=true;delete root.dataset.selectedModel;root.setAttribute('aria-busy','false');term=value.trim().toLowerCase();search.value=value;render();},selected:()=>selected,destroy(){disposed=true;serial++;componentSerial++;compactMedia.removeEventListener('change',render);orbit.destroy();root.replaceChildren();}};
}
