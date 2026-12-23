// Spherical navigation coordinates are deterministic, not learned weight embeddings.
const svg=(tag,attrs={},text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};
const turn=Math.PI*2;
const phase=id=>{let h=0;for(const c of id)h=(h*31+c.charCodeAt(0))>>>0;return h/4294967296*turn;};
let instance=0;
export function modelOrbit(root,{activate,onMotion=()=>{}}){
 const reduce=matchMedia('(prefers-reduced-motion:reduce)'),compact=matchMedia('(max-width:600px)'),uid='globe-'+ ++instance;
 const positions=new Map();let anchor='';
 let nodes=[],edges=[],grid=[],mode='',yaw=0,pitch=.32,frame=0,last=0,drag=null,moved=false,disposed=false,visible=false,motionState=null,wantsMotion=true,active=false,tween=null;
 const state=()=>tween?'settling':wantsMotion&&!reduce.matches&&visible&&!document.hidden&&!root.matches(':hover')&&!root.contains(document.activeElement)&&active?'running':'paused';
 const project=([x,y,z])=>{const a=x*Math.cos(yaw)+z*Math.sin(yaw),b=z*Math.cos(yaw)-x*Math.sin(yaw);return {x:350+a,y:345+y*Math.cos(pitch)-b*Math.sin(pitch),z:y*Math.sin(pitch)+b*Math.cos(pitch)};};
 function stopTween(){if(tween){const done=tween.done;tween=null;done();}}
 function schedule(){cancelAnimationFrame(frame);root.dataset.motion=state();const next=wantsMotion&&!reduce.matches,key=String(next)+reduce.matches;if(key!==motionState){motionState=key;onMotion(next);}if(active&&(tween||state()==='running'))frame=requestAnimationFrame(tick);}
 function tick(now){if(disposed)return;if(now-last<32){frame=requestAnimationFrame(tick);return;}const dt=Math.min(60,now-(last||now));last=now;
  if(tween){const t=reduce.matches?1:Math.min(1,(now-tween.start)/700),e=1-(1-t)**3;yaw=tween.yaw+tween.delta*e;pitch=tween.pitch+(tween.targetPitch-tween.pitch)*e;if(t===1)stopTween();}
  else if(state()==='running')yaw+=dt*.000045;
  paint();schedule();
 }
 function paint(){
  root.dataset.yaw=yaw.toFixed(5);root.dataset.motion=state();
  for(const r of grid)r.node.setAttribute('d',r.points.map((p,i)=>{const v=project(p);return `${i?'L':'M'}${v.x.toFixed(1)},${v.y.toFixed(1)}`;}).join(' '));
  const map=new Map();
  for(const n of nodes){const p=n.kind==='model'?n.fixed:project(n.xyz);map.set(n.id,p);n.element.setAttribute('transform',`translate(${p.x.toFixed(2)} ${p.y.toFixed(2)})`);if(n.kind!=='model'){n.element.dataset.depth=p.z.toFixed(2);n.element.style.setProperty('--depth',(.26+.74*(p.z+215)/430).toFixed(3));}}
  const occupied=[];for(const n of nodes.filter(n=>n.labelNode).sort((a,b)=>(b.selected-a.selected)||(map.get(b.id).z-map.get(a.id).z))){const p=map.get(n.id);let shown=false;if(p.z>=0||n.selected)for(const dy of [-21,32,-45,56]){const box={x:p.x-n.labelWidth/2,y:p.y+dy-n.labelHeight,w:n.labelWidth,h:n.labelHeight};if(occupied.some(b=>box.x<b.x+b.w+8&&box.x+box.w+8>b.x&&box.y<b.y+b.h+5&&box.y+box.h+5>b.y))continue;n.labelNode.setAttribute('y',dy);occupied.push(box);shown=true;break;}n.labelNode.style.visibility=shown?'visible':'hidden';}
  for(const e of edges){const a=map.get(e.from),b=map.get(e.to);if(a&&b)e.node.setAttribute('d',`M${a.x},${a.y} Q350,345 ${b.x},${b.y}`);}
 }
 function settle(delta,targetPitch=pitch){wantsMotion=false;stopTween();return new Promise(done=>{tween={yaw,pitch,delta,targetPitch,start:performance.now(),done};if(!active||!visible||reduce.matches){yaw+=delta;pitch=targetPitch;stopTween();paint();}schedule();});}
 function focus(id){const n=nodes.find(n=>n.id===id),angle=n&&n.kind!=='model'?Math.atan2(n.xyz[2],n.xyz[0]):phase(id),target=angle-Math.PI/2;return settle(Math.atan2(Math.sin(target-yaw),Math.cos(target-yaw)),.22);}
 function build(rows,links,nextMode,{interior=[],anchorId=''}={}){
  if(anchor!==anchorId){positions.clear();anchor=anchorId;}
  const oldFocus=root.contains(document.activeElement)?document.activeElement.dataset.orbitId:null;stopTween();mode=nextMode;active=true;root.replaceChildren();nodes=[];edges=[];grid=[];
  root.setAttribute('viewBox',compact.matches?'40 25 620 650':'-180 0 1060 700');
  const unit=(compact.matches?620:1060)/Math.max(1,root.getBoundingClientRect().width);root.style.setProperty('--globe-text-size',12*unit+'px');
  const defs=svg('defs'),gradient=svg('radialGradient',{id:uid,cx:'38%',cy:'30%',r:'70%'});gradient.append(svg('stop',{offset:0,'stop-color':'var(--globe-light)'}),svg('stop',{offset:'.65','stop-color':'var(--globe-body)'}),svg('stop',{offset:1,'stop-color':'var(--globe-edge)'}));defs.append(gradient);root.append(defs);
  const base=svg('g',{'aria-hidden':'true',class:'atlas-globe-base'});base.append(svg('ellipse',{cx:350,cy:628,rx:180,ry:14,class:'atlas-globe-shadow'}),svg('path',{d:'M350 603 L350 627 M297 628 L403 628',class:'atlas-globe-stand'}),svg('ellipse',{cx:350,cy:345,rx:275,ry:258,transform:'rotate(-14 350 345)',class:'atlas-globe-holder'}),svg('ellipse',{cx:350,cy:345,rx:287,ry:270,transform:'rotate(-14 350 345)',class:'atlas-globe-rim'}),svg('circle',{cx:350,cy:345,r:215,fill:`url(#${uid})`,class:'atlas-globe-shell'}));root.append(base);
  const mesh=svg('g',{'aria-hidden':'true',class:'atlas-globe-mesh'});root.append(mesh);
  for(let k=0;k<10;k++){const points=Array.from({length:73},(_,i)=>{const a=i*turn/72;if(k<6){const b=k*Math.PI/6;return [215*Math.cos(a)*Math.cos(b),215*Math.sin(a),215*Math.cos(a)*Math.sin(b)];}const y=(k-7.5)*75,r=Math.sqrt(215**2-y*y);return [r*Math.cos(a),y,r*Math.sin(a)];});const node=svg('path');grid.push({points,node});mesh.append(node);}
  const linkLayer=svg('g',{'aria-hidden':'true'});root.append(linkLayer);
  const combined=[...rows,...interior.filter(n=>!rows.some(r=>r.id===n.id))],models=combined.filter(n=>n.kind==='model'),parts=combined.filter(n=>n.kind==='component'),storage=combined.filter(n=>n.kind==='storage');
  for(const [i,row]of combined.entries()){
   const n={...row},model=n.kind==='model',a=model?-Math.PI/2+models.indexOf(row)*turn/models.length:.35+parts.indexOf(row)*turn/Math.max(1,parts.length),e=parts.indexOf(row)%2?.5:-.5,r=175;
   n.fixed={x:350+Math.cos(a)*275,y:345+Math.sin(a)*258,z:0};n.xyz=positions.get(n.id)||(n.kind==='storage'?[(storage.indexOf(row)-(storage.length-1)/2)*105,125,55]:[r*Math.cos(a)*Math.cos(e),r*Math.sin(e),r*Math.sin(a)*Math.cos(e)]);if(!model)positions.set(n.id,n.xyz);
   const g=svg('g',{class:'atlas-node atlas-orbit-node','data-orbit-id':n.id,'data-layer':model?'holder':n.kind==='storage'?'storage':'architecture','data-color':n.color||'teal','data-selected':String(Boolean(n.selected)),...(model?{'data-model-id':n.id}:n.kind==='component'?{'data-component-id':n.id}:{}),role:'button',tabindex:i===0?'0':'-1','aria-label':n.label,'aria-pressed':String(Boolean(n.selected))});
   const hit=22*unit;
   g.append(svg('circle',{r:Math.max(model?14:12,hit),class:'atlas-hit'}),svg('circle',{r:model?(n.selected?11:6):5+8*Math.sqrt(n.strength??.5),class:'atlas-dot'}),svg('title',{},n.label));
   if(!model){const label=svg('text',{x:0,y:-21,'text-anchor':'middle',class:'atlas-core-label'},n.shortLabel||n.label.slice(0,23));g.append(label);n.labelNode=label;n.labelHeight=14*unit;}
   else if(compact.matches)g.append(svg('text',{y:-22,'text-anchor':'middle',class:'atlas-node-label'},n.selected?'●':models.indexOf(row)));
   g.onclick=()=>{if(!moved)activate(n);};g.onkeydown=event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();moved=false;activate(n);return;}const j=event.key==='ArrowRight'||event.key==='ArrowDown'?(i+1)%nodes.length:event.key==='ArrowLeft'||event.key==='ArrowUp'?(i+nodes.length-1)%nodes.length:event.key==='Home'?0:event.key==='End'?nodes.length-1:null;if(j!==null){event.preventDefault();nodes.forEach((other,k)=>other.element.setAttribute('tabindex',k===j?'0':'-1'));nodes[j].element.focus();}};
   n.element=g;nodes.push(n);root.append(g);if(n.labelNode)n.labelWidth=n.labelNode.getComputedTextLength();
  }
  if(!compact.matches)for(const right of [false,true]){const side=nodes.filter(n=>n.kind==='model'&&(n.fixed.x>=350)===right).sort((a,b)=>a.fixed.y-b.fixed.y);for(const [i,n]of side.entries()){const x=right?645:55,y=145+(i+.5)*405/side.length,dx=x-n.fixed.x,dy=y-n.fixed.y,label=svg('g',{class:'atlas-label'});n.element.append(svg('path',{d:`M0,0 L${dx+(right?-10:10)},${dy}`,class:'atlas-label-link'}));label.append(svg('rect',{x:right?dx:dx-210,y:dy-22,width:210,height:44,fill:'transparent'}));const text=svg('text',{x:dx,y:dy+5,'text-anchor':right?'start':'end',class:'atlas-node-label'},n.label);label.append(text);n.element.append(label);let limit=n.label.length;while(text.getComputedTextLength()>210&&limit>8)text.textContent=n.label.slice(0,--limit)+'…';}}
  for(const l of links){const b=nodes.find(n=>n.id===l.to);if(!b)continue;const node=svg('path',{class:'atlas-edge','data-kind':l.kind,'data-color':b.color,...(Number.isFinite(l.score)?{'data-score':l.score}:{}),'stroke-width':.6+3*(l.score??50)/100});node.style.setProperty('--strength',(l.score??50)/100);edges.push({...l,node});linkLayer.append(node);}
  paint();if(oldFocus){const target=nodes.find(n=>n.id===oldFocus);if(target){nodes.forEach(n=>n.element.setAttribute('tabindex',n===target?'0':'-1'));target.element.focus({preventScroll:true});}}schedule();
 }
 const intersect=new IntersectionObserver(entries=>{visible=entries.at(-1).isIntersecting;if(!visible)stopTween();schedule();},{threshold:.1});intersect.observe(root);
 const visibility=()=>{if(document.hidden)stopTween();schedule();};document.addEventListener('visibilitychange',visibility);reduce.addEventListener('change',visibility);
 root.onpointerenter=root.onfocusin=schedule;root.onpointerleave=()=>{drag=null;schedule();};root.onfocusout=()=>queueMicrotask(schedule);
 root.onpointerdown=e=>{if(e.button!==0)return;moved=false;drag={x:e.clientX,y:e.clientY,yaw,pitch};};
 root.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)<6&&!moved)return;moved=true;wantsMotion=false;stopTween();root.setPointerCapture(e.pointerId);yaw=drag.yaw+dx/150;pitch=Math.max(-1,Math.min(1,drag.pitch+dy/220));paint();schedule();};root.onpointerup=root.onpointercancel=()=>{drag=null;};
 return {set:build,focus,toggle(){wantsMotion=!wantsMotion;stopTween();schedule();},rotate:delta=>settle(delta),reset(){wantsMotion=false;stopTween();yaw=0;pitch=.32;paint();schedule();},pause(){active=false;stopTween();cancelAnimationFrame(frame);root.replaceChildren();root.dataset.motion='paused';},destroy(){disposed=true;active=false;stopTween();cancelAnimationFrame(frame);intersect.disconnect();document.removeEventListener('visibilitychange',visibility);reduce.removeEventListener('change',visibility);for(const name of ['onpointerdown','onpointermove','onpointerup','onpointercancel','onpointerenter','onpointerleave','onfocusin','onfocusout'])root[name]=null;}};
}
