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

/** SVG overview with equivalent native controls for selection and drill-down. */
export function mountModelAtlas(root,{atlas,request,onQuery,onCompare,onSelect=()=>{},onEvidence=null,inspectionSummary=null,searchRecords=null,onSearch=()=>{}}) {
  const layout=radialAtlasLayout(atlas),nodes=new Map(layout.nodes.map(n=>[n.id,n])),compactMedia=matchMedia('(max-width:600px)');
  let selected=null,detail=null,view='models',groupFilter='',term='',serial=0,componentSerial=0,
    component=null,shared=null,componentPage=0,disposed=false;
  root.replaceChildren();root.className='model-atlas';
  const top=el('div',null,'atlas-toolbar'),searchLabel=el('label','Find in the map'),search=el('input');
  search.type='search';search.placeholder='Model name or architecture';search.setAttribute('aria-label','Find a model in the atlas');searchLabel.append(search);
  const modes=el('div',null,'atlas-modes');modes.setAttribute('role','group');modes.setAttribute('aria-label','Atlas view');
  const modelMode=button('Models',()=>setView('models')),insideMode=button('Inside model',()=>setView('inside'));
  insideMode.disabled=true;modes.append(modelMode,insideMode);top.append(searchLabel,modes);root.append(top);
  const groups=el('div',null,'atlas-filters');groups.setAttribute('role','group');groups.setAttribute('aria-label','Model groups');
  const filters=new Map(),groupSelect=el('select');groupSelect.className='atlas-group-select';groupSelect.setAttribute('aria-label','Filter atlas model group');
  for(const g of [{id:'',label:'All',count:atlas.nodes.length},...atlas.groups]){
    groupSelect.add(new Option(`${g.label} · ${g.count}`,g.id));
    const b=button(`${g.label} ${g.count}`,()=>{groupFilter=g.id;render();});b.dataset.color=g.color||'slate';filters.set(g.id,b);groups.append(b);
  }
  groupSelect.onchange=()=>{groupFilter=groupSelect.value;render();};root.append(groupSelect,groups);
  const content=el('div',null,'atlas-content'),chart=el('div',null,'atlas-chart'),graphic=svgEl('svg',{viewBox:'0 0 700 700',role:'group','aria-label':'Model atlas. Arrow keys move between visible nodes; Enter selects.'}),panel=el('section',null,'atlas-panel');
  graphic.classList.add('atlas-svg');panel.setAttribute('aria-label','Selected model and its evidence');
  chart.append(graphic);
  const caption=el('p',null,'atlas-caption');chart.append(caption);content.append(chart,panel);root.append(content);
  const live=el('p',null,'atlas-status');live.setAttribute('role','status');live.setAttribute('aria-live','polite');root.append(live);
  const legend=el('div',null,'atlas-legend');
  for(const [kind,label]of [['declared','Declared parent repository'],['arithmetic','Recorded weight comparison'],['structure','Structure similarity']]){const n=el('span',label);n.dataset.kind=kind;legend.append(n);}
  root.append(legend);
  const listing=el('details',null,'atlas-list'),listHeading=el('summary','Browse models as a list'),list=el('div',null,'atlas-list-items');listing.append(listHeading,list);root.append(listing);
  search.oninput=()=>{term=search.value.trim().toLowerCase();render();live.textContent=`${visibleNodes().length} models visible in the map.`;onSearch(search.value);};
  function setView(next){view=next;componentSerial++;component=null;render();if(next==='inside')renderComponents();else if(detail)renderModelPanel();}
  function visibleNodes(){const matches=term&&searchRecords?new Set(searchRecords(term).map(r=>r.id)):null;return layout.nodes.filter(n=>(!groupFilter||n.group===groupFilter)&&(!term||(matches?matches.has(n.id):term.split(/\s+/).every(word=>(n.label+' '+n.architecture.join(' ')).toLowerCase().includes(word)))));}
  function render(){
    const focused=graphic.contains(document.activeElement)?document.activeElement?.getAttribute('data-model-id'):null;
    modelMode.setAttribute('aria-pressed',String(view==='models'));insideMode.setAttribute('aria-pressed',String(view==='inside'));
    for(const [id,b]of filters)b.setAttribute('aria-pressed',String(groupFilter===id));
    groups.hidden=view==='inside';groupSelect.hidden=view==='inside';groupSelect.value=groupFilter;searchLabel.hidden=view==='inside';
    graphic.replaceChildren();graphic.setAttribute('viewBox',compactMedia.matches?'70 70 560 560':'-170 -40 1040 780');
    root.dataset.compact=String(compactMedia.matches);graphic.dataset.selection=String(Boolean(selected));
    if(view==='inside'&&detail)renderInside();else if(compactMedia.matches&&detail&&!term&&!groupFilter)renderConnections();else renderMap();
    if(view==='models'&&(term||groupFilter))renderFiltered();else if(!selected)renderWelcome();
    const visible=visibleNodes();listHeading.textContent=`Browse ${visible.length} models as a list`;
    list.replaceChildren(...visible.map(n=>button(n.label,()=>select(n.id),n.id===selected?'is-selected':'')));
    for(const b of list.querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.classList.contains('is-selected')));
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
      const relations=[];
      for(const d of atlas.declarations){
        if(d.child===selected)for(const parent of d.parents)relations.push({from:parent,to:selected,kind:'declared'});
        else if(d.parents.includes(selected))relations.push({from:selected,to:d.child,kind:'declared'});
      }
      for(const r of atlas.comparisons)if(r.from===selected||r.to===selected)relations.push({...r,kind:'arithmetic'});
      for(const n of detail?.neighbors||[])relations.push({from:selected,to:n.id,kind:'structure',score:n.score});
      const seen=new Set();
      for(const r of relations){
        const key=[r.from,r.to,r.kind].join('|');if(seen.has(key)||!ids.has(r.from)||!ids.has(r.to))continue;seen.add(key);
        const a=nodes.get(r.from),b=nodes.get(r.to);if(!a||!b)continue;connected.add(a.id);connected.add(b.id);
        const [ax,ay]=pos(a.angle),[bx,by]=pos(b.angle),length=Math.hypot(bx-ax,by-ay)||1;
        const offset={declared:-22,arithmetic:0,structure:22}[r.kind],direction=r.from<r.to?1:-1;
        const control=[350-(by-ay)/length*offset*direction,350+(bx-ax)/length*offset*direction];
        lines.append(svgEl('path',{d:`M${ax},${ay} Q${control} ${bx},${by}`,class:'atlas-edge','data-kind':r.kind,'stroke-width':r.kind==='structure'?1.2+2.2*r.score/100:2}));
      }
    }
    const focusable=[],labels=[];
    for(const n of layout.nodes){
      const isVisible=ids.has(n.id),[x,y]=pos(n.angle),g=atlas.groups.find(g=>g.id===n.group);
      const dot=svgEl('g',{transform:`translate(${x} ${y})`,class:'atlas-node','data-model-id':n.id,'data-color':g.color,'data-selected':String(n.id===selected),'data-linked':String(connected.has(n.id)),opacity:isVisible?1:.13});
      if(isVisible){dot.setAttribute('role','button');dot.setAttribute('tabindex',focusable.length===0?'0':'-1');dot.setAttribute('aria-label',`${n.label}, ${n.graph?'graph profile':'tensor profile'}`);dot.setAttribute('aria-pressed',String(n.id===selected));dot.onclick=()=>select(n.id);focusable.push(dot);}
      dot.append(svgEl('circle',{r:13,class:'atlas-hit'}),svgEl(n.graph?'rect':'circle',n.graph?{x:-4.5,y:-4.5,width:9,height:9,rx:2,class:'atlas-dot'}:{r:4.5,class:'atlas-dot'}),svgEl('title',{},n.label));
      const rank=(detail?.neighbors||[]).findIndex(peer=>peer.id===n.id);
      if(isVisible&&!compactMedia.matches)labels.push({node:dot,angle:n.angle,x,y,label:(rank>=0?`${rank+1}. `:'')+short(n.label)});
      else if(isVisible&&visible.length<=10){
        const right=Math.cos(n.angle)>=0;dot.append(svgEl('text',{x:right?12:-12,y:4,'text-anchor':right?'start':'end',class:'atlas-node-label'},clip(short(n.label),9)));
      }
      graphic.append(dot);
    }
    keyboard(focusable);outerLabels(labels);
    if(compactMedia.matches)center(selected?short(nodes.get(selected).label):'Model atlas',`${visible.length} public artifacts`,'Choose a model');
    caption.textContent=`${visible.length} of ${atlas.nodes.length} models · square: graph · circle: tensor profile. Select a name to follow its connections. Groups organize tasks; distance is not similarity.`;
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
  function renderConnections(){
    const rows=new Map();
    for(const d of atlas.declarations){
      if(d.child===selected)for(const id of d.parents)rows.set(id,{id,kind:'declared'});
      else if(d.parents.includes(selected))rows.set(d.child,{id:d.child,kind:'declared'});
    }
    for(const r of atlas.comparisons)if(r.from===selected||r.to===selected){const id=r.from===selected?r.to:r.from;if(!rows.has(id))rows.set(id,{id,kind:'arithmetic'});}
    for(const [i,n]of detail.neighbors.entries())if(!rows.has(n.id))rows.set(n.id,{id:n.id,kind:'structure',rank:i+1});
    const visible=[...rows.values()].slice(0,6),items=[];
    visible.forEach((r,i)=>{
      const angle=-Math.PI/2+(i+.5)*2*Math.PI/visible.length,[x,y]=pos(angle,185),model=nodes.get(r.id);
      graphic.append(svgEl('path',{d:`M${pos(angle,120)} L${x},${y}`,class:'atlas-edge','data-kind':r.kind,'stroke-width':2,'aria-hidden':'true'}));
      const n=svgEl('g',{transform:`translate(${x} ${y})`,class:'atlas-component atlas-focus-model',role:'button',tabindex:i?'-1':'0','data-model-id':r.id,'aria-label':model.label});
      n.append(svgEl('circle',{r:23}),svgEl('text',{'text-anchor':'middle',y:6,class:'atlas-component-count'},r.rank||'•'),svgEl('text',{'text-anchor':'middle',y:46,class:'atlas-node-label'},clip(short(model.label),13)),svgEl('title',{},model.label));
      n.onclick=()=>select(r.id);graphic.append(n);items.push(n);
    });keyboard(items);center(short(nodes.get(selected).label),nodes.get(selected).format.toUpperCase(),'Select a connected model');
    caption.textContent=`${visible.length} selected connections. Full names and evidence are listed below; use the model list to explore the whole catalog.`;
  }
  function center(title,sub,help){
    const g=svgEl('g',{'aria-hidden':'true',class:'atlas-center'});g.append(svgEl('circle',{cx:350,cy:350,r:119}),svgEl('text',{x:350,y:337,'text-anchor':'middle',class:'atlas-center-title'},clip(title,compactMedia.matches?13:27)),svgEl('text',{x:350,y:365,'text-anchor':'middle',class:'atlas-center-sub'},sub),svgEl('text',{x:350,y:392,'text-anchor':'middle',class:'atlas-center-help'},clip(help,43)));graphic.append(g);
  }
  function keyboard(items){
    for(const [i,node]of items.entries())node.onkeydown=e=>{
      if(e.key==='Enter'||e.key===' '){e.preventDefault();Promise.resolve(node.onclick()).then(()=>panel.querySelector('h3')?.focus({preventScroll:true}));return;}
      const next=e.key==='ArrowRight'||e.key==='ArrowDown'?(i+1)%items.length:e.key==='ArrowLeft'||e.key==='ArrowUp'?(i-1+items.length)%items.length:e.key==='Home'?0:e.key==='End'?items.length-1:null;
      if(next!==null){e.preventDefault();items.forEach((n,j)=>n.setAttribute('tabindex',j===next?'0':'-1'));items[next].focus();}
    };
  }
  function renderInside(){
    if(component&&shared){renderShared();return;}
    const all=detail.components.groups,rows=all.slice(componentPage*PAGE_SIZE,componentPage*PAGE_SIZE+PAGE_SIZE),items=[],labels=[];
    rows.forEach((g,i)=>{
      const angle=-Math.PI/2+(i+.5)*2*Math.PI/Math.max(rows.length,1),[x,y]=pos(angle,compactMedia.matches?180:224);
      graphic.append(svgEl('path',{d:`M${pos(angle,126)} L${x},${y}`,class:'atlas-containment','aria-hidden':'true'}));
      const node=svgEl('g',{transform:`translate(${x} ${y})`,class:'atlas-component','data-component-id':g.id,'data-selected':String(component?.id===g.id),role:'button',tabindex:i?'-1':'0','aria-label':`${g.label}, ${g.count} ${g.unit}`});
      node.append(svgEl('circle',{r:24}),svgEl('text',{'text-anchor':'middle',y:5,class:'atlas-component-count'},g.count.toLocaleString()),svgEl('title',{},`${g.label}: ${g.count} ${g.unit}`));
      const label=`${componentPage*PAGE_SIZE+i+1}. ${g.label}`;
      if(compactMedia.matches)node.append(svgEl('text',{x:0,y:46,'text-anchor':'middle',class:'atlas-node-label'},clip(g.label,14)));
      else labels.push({node,angle,x,y,label});
      node.onclick=()=>selectComponent(g);items.push(node);graphic.append(node);
    });keyboard(items);outerLabels(labels);
    center(short(nodes.get(selected).label),`${all.length} ${detail.components.kind==='graph'?'patterns':'named groups'}`,'Choose a part to find shared structure');
    caption.textContent=detail.components.boundary;
  }
  function renderShared(){
    const own=nodes.get(selected),rows=[{id:selected,label:own.label,own:true},...shared.peers.slice(0,6)],items=[];
    rows.forEach((p,i)=>{
      const angle=-Math.PI/2+i*2*Math.PI/rows.length,[x,y]=pos(angle,compactMedia.matches?180:215);
      graphic.append(svgEl('path',{d:`M${pos(angle,126)} L${x},${y}`,class:p.own?'atlas-containment':'atlas-edge','data-kind':'structure','stroke-width':2,'aria-hidden':'true'}));
      const node=svgEl('g',{transform:`translate(${x} ${y})`,class:'atlas-component','data-peer-id':p.id,role:'button',tabindex:i?'-1':'0','aria-label':p.label});
      node.append(svgEl('circle',{r:24}),svgEl('text',{'text-anchor':'middle',y:5,class:'atlas-component-count'},p.own?'↩':shared.kind==='graph'?p.occurrences:p.matched),svgEl('title',{},p.label));
      node.append(svgEl('text',{x:0,y:43,'text-anchor':'middle',class:'atlas-node-label'},clip(short(p.label),compactMedia.matches?13:24)));
      node.onclick=p.own?()=>{componentSerial++;component=null;render();renderComponents();}:()=>select(p.id);items.push(node);graphic.append(node);
    });keyboard(items);
    center('Shared structure',`${shared.peers.length} matching models`,'Select a model to explore its parts');
    caption.textContent=shared.kind==='graph'?'Counts show occurrences of the selected two-hop skeleton pattern. Dotted lines show shared structure, not derivation.':'Counts show matched tensor-name/shape records for this group. They do not establish a whole-module match or weight equality.';
  }
  function renderFiltered(){
    const rows=visibleNodes(),extra=term&&!groupFilter&&searchRecords?searchRecords(term).filter(r=>!nodes.has(r.id)):[],total=rows.length+extra.length;panel.replaceChildren(el('p','CATALOG FILTER','atlas-kicker'),el('h3',`${total} matching ${total===1?'model':'models'}`));
    if(!total)panel.append(el('p','Try a different model name or choose All groups.'));
    const results=el('div',null,'atlas-example-list');for(const n of rows.slice(0,12))results.append(button(n.label,()=>select(n.id)));panel.append(results);
    if(extra.length){panel.append(el('h4','Inspection records'),el('p','These models have inspection evidence but no structural comparison profile in this snapshot.','note'));for(const n of extra.slice(0,12))panel.append(button(n.title,()=>onEvidence?.(n.id),'atlas-related'));}
    if(rows.length>12)panel.append(el('p','Open the model list below for all matches.','note'));
  }
  function renderWelcome(){
    panel.replaceChildren(el('p','EXPLORE THE CATALOG','atlas-kicker'),el('h3','Every model has a structure.'),el('p','Choose a model to see its closest structures, declared parents, and recorded weight comparisons. Open it to explore the parts that other models share.'));
    const examples=el('div',null,'atlas-example-list');
    for(const [label,term]of [['MobileNet · graph','google/tflite-mobilenet'],['Qwen · language + vision','Qwen/Qwen3.5-0.8B'],['Whisper · speech','openai/whisper-large']]){const model=atlas.nodes.find(n=>n.label.startsWith(term));if(model)examples.append(button(label,()=>select(model.id)));}
    panel.append(examples,el('p','Declared relationships and measured structure stay separate. A matching pattern is not a claim of common origin.','note'));
  }
  async function select(id,{navigate=true}={}){
    if(!nodes.has(id)||disposed)return;
    if(navigate)onSelect(id);term='';search.value='';groupFilter='';
    const generation=++serial;componentSerial++;selected=id;detail=null;component=null;componentPage=0;view='models';insideMode.disabled=true;
    root.dataset.selectedModel=id;root.setAttribute('aria-busy','true');
    const node=nodes.get(id);panel.replaceChildren(el('p',node.format.toUpperCase(),'atlas-kicker'),el('h3',node.label),el('p','Loading architecture and related models…'));
    live.textContent=`Loading ${node.label}.`;render();
    try{
      const result=await request('atlas-model',{id});if(disposed||generation!==serial)return;
      detail=result;insideMode.disabled=!detail.components.groups.length;renderModelPanel();render();if(navigate&&matchMedia('(max-width:850px)').matches)panel.scrollIntoView({block:'start'});live.textContent=`${node.label}: ${detail.neighbors.length} structural neighbors and ${detail.components.groups.length} internal groups available.`;
    }catch(error){if(generation===serial&&!disposed){panel.append(el('p','The model profile could not load. '+error.message),button('Retry model',()=>select(id)));live.textContent='Model profile unavailable. Retry or choose another model.';}}
    finally{if(generation===serial&&!disposed)root.setAttribute('aria-busy','false');}
  }
  async function navigate(action){
    const controls=[...panel.querySelectorAll('button')];controls.forEach(b=>b.disabled=true);
    live.textContent='Opening the comparison…';
    try{await action();live.textContent='Comparison opened below the catalog.';}
    catch(error){live.textContent=error.message;}
    finally{controls.forEach(b=>b.disabled=false);}
  }
  function heading(){const n=nodes.get(selected);panel.replaceChildren(el('p',`${n.format.toUpperCase()} · ${n.tensors.toLocaleString()} tensors`,'atlas-kicker'),el('h3',n.label),el('p',n.task?`${n.task} · declared task`:n.architecture.length?n.architecture.join(' / '):`${n.graph?'Graph':'Tensor'} inventory · task undeclared`,'note'));panel.querySelector('h3').tabIndex=-1;}
  function renderModelPanel(){
    if(!detail)return;heading();
    const actions=el('div',null,'atlas-actions');actions.append(button('Use as comparison query',()=>navigate(()=>onQuery(selected)),'primary'),button('Explore internal structure',()=>setView('inside')));
    const page=el('a','Model evidence ↗');page.href=modelPagePath(nodes.get(selected).label);actions.append(page);panel.append(actions);
    if(onEvidence){panel.append(el('p',inspectionSummary?.(selected)||'Recorded evidence','note'),button('Inspection & BOM',()=>onEvidence(selected)));}
    const declared=atlas.declarations.filter(d=>d.child===selected||d.parents.includes(selected));if(declared.length)panel.append(el('h4','Declared lineage'));
    for(const d of declared){const parent=d.child===selected,label=parent?d.parent_repository:nodes.get(d.child)?.label;const row=el('div',null,'atlas-relation');row.dataset.kind='declared';row.append(el('strong',parent?'Declared parent':'Declared child'),el('span',label));
      const target=parent?(d.parents.length===1?d.parents[0]:null):d.child;
      if(target)row.append(button('Explore model',()=>select(target)));
      else row.append(el('small',d.parents.length?'Parent repository has multiple indexed artifacts; revision unspecified.':'Parent repository is not indexed here.'));
      if(d.source&&/^https:\/\//.test(d.source)){const source=el('a','Publisher declaration ↗');source.href=d.source;row.append(source);}
      panel.append(row);
    }
    if(declared.length)panel.append(el('p','Repository-level declarations do not bind a particular parent file or revision.','note'));
    const receipts=atlas.comparisons.filter(r=>r.from===selected||r.to===selected);if(receipts.length){panel.append(el('h4','Recorded weight comparisons'));const pairs=new Map();for(const r of receipts){const peer=r.from===selected?r.to:r.from;if(!pairs.has(peer))pairs.set(peer,[]);pairs.get(peer).push(r);}for(const [id,rows]of pairs)panel.append(button(`${short(nodes.get(id).label)} · ${rows.length} procedures`,()=>navigate(()=>onCompare(selected,id)),'atlas-related'));panel.append(el('p','Open a comparison to inspect each procedure, its outcome and coverage.','note'));}
    if(!declared.length&&!receipts.length)panel.append(el('p','No parent declaration or file-bound weight comparison in this snapshot.','note'));
    panel.append(el('h4','Closest recorded structures'));
    if(!detail.neighbors.length)panel.append(el('p','No shared features under this metric in the indexed profiles.','note'));
    for(const [rank,n]of detail.neighbors.entries()){const b=button(null,()=>navigate(()=>onCompare(selected,n.id)),'atlas-related');b.append(el('span',String(rank+1).padStart(2,'0'),'atlas-neighbor-rank'),el('span',short(nodes.get(n.id).label)),el('strong',pct(n.score)));b.title=n.label;b.dataset.peerId=n.id;b.dataset.score=n.score;panel.append(b);}
    panel.append(el('p',`${detail.basis==='skeleton'?'Width-independent compute skeleton':'Tensor names and shapes'} · scores describe retrieval, not ancestry.`,'note'));
  }
  function renderComponents(){
    if(!detail)return;heading();panel.append(el('h4',detail.components.label),el('p',detail.components.boundary,'note'));
    const rows=detail.components.groups.slice(componentPage*PAGE_SIZE,componentPage*PAGE_SIZE+PAGE_SIZE),list=el('div',null,'atlas-component-list');
    for(const g of rows){const b=button(null,()=>selectComponent(g));b.setAttribute('aria-pressed',String(component?.id===g.id));const name=el('span',`${detail.components.groups.indexOf(g)+1}. ${g.label}`);if(g.descriptor)name.append(el('small',g.descriptor,'atlas-descriptor'));if(g.context&&detail.components.groups.some(other=>other.id!==g.id&&other.label===g.label&&other.descriptor===g.descriptor))name.append(el('small',g.context,'atlas-descriptor'));b.append(name,el('small',`${g.count} ${g.unit}`));list.append(b);}panel.append(list);
    if(detail.components.groups.length>PAGE_SIZE){const nav=el('div',null,'atlas-actions'),previous=button('Previous groups',()=>pageComponents(-1)),next=button('Next groups',()=>pageComponents(1));previous.disabled=componentPage===0;next.disabled=(componentPage+1)*PAGE_SIZE>=detail.components.groups.length;nav.append(previous,el('span',`${componentPage+1} / ${Math.ceil(detail.components.groups.length/PAGE_SIZE)}`),next);panel.append(nav);}
  }
  function pageComponents(delta){componentSerial++;componentPage+=delta;component=null;render();renderComponents();}
  async function selectComponent(g){
    component=g;shared=null;view='inside';const generation=++componentSerial,model=selected;render();heading();
    panel.append(button('← All internal groups',()=>{componentSerial++;component=null;renderComponents();render();}),el('h4',g.label),el('p',`${g.count} ${g.unit}`));
    const evidence=el('details');evidence.append(el('summary','Recorded locations and attributes'));
    if(g.locations)evidence.append(el('p',g.locations.map(id=>'#'+id).join(', ')));
    for(const example of g.examples){evidence.append(el('p',example.name?`${example.name} · [${example.shape.join(' × ')}] · ${example.dtype}`:`#${example.id} ${example.op}`));for(const p of example.properties||[])evidence.append(el('small',`${p.field}: ${p.value}`));}
    if(g.context)panel.append(el('p',g.context,'note'));
    panel.append(el('p',g.descriptor||detail.components.boundary,'note'),evidence,el('h4','Shared across models'));const peers=el('div',null,'atlas-shared');peers.textContent='Looking for the same recorded features…';panel.append(peers);
    live.textContent=`Finding models that share ${g.label}.`;
    try{const result=await request('atlas-component',{id:model,component:g.id});if(disposed||generation!==componentSerial||model!==selected)return;
      shared=result;render();peers.replaceChildren();if(!result.peers.length)peers.append(el('p','No matching component features in other indexed models.'));
      for(const p of result.peers.slice(0,8)){const b=button(null,()=>navigate(()=>onCompare(model,p.id)),'atlas-related');b.append(el('span',short(p.label)),el('strong',result.kind==='graph'?`${p.occurrences} occurrences`:`${p.matched}/${p.total} records`));peers.append(b);}
      peers.append(el('p',`${result.peers.length} models share features. ${result.kind==='graph'?'Exact skeleton-neighborhood matches; not unique block correspondence.':'Matching normalized tensor names and shapes; no execution graph or weight equality inferred.'}`,'note'));
      live.textContent=`${result.peers.length} indexed models share this component’s features.`;
    }catch(error){if(generation===componentSerial&&!disposed)peers.replaceChildren(el('p','Component lookup failed. '+error.message),button('Retry component',()=>selectComponent(g)));}
  }
  compactMedia.addEventListener('change',render);
  render();
  return {select,filter(value){serial++;componentSerial++;selected=null;detail=null;component=null;view='models';insideMode.disabled=true;delete root.dataset.selectedModel;root.setAttribute('aria-busy','false');term=value.trim().toLowerCase();search.value=value;render();},selected:()=>selected,destroy(){disposed=true;serial++;componentSerial++;compactMedia.removeEventListener('change',render);root.replaceChildren();}};
}
