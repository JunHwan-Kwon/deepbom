import {modelPresentation,modelShape as shape} from './model-presentation.js';
import {operatorFamily,OPERATOR_FAMILIES} from './operator-family.js';
const node=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
const tone=dtype=>/^(BF16|BFLOAT16|F16|FLOAT16)$/.test(dtype)?'half':/^(F8|FLOAT8|Q|IQ)/.test(dtype)?'compact':/^(I|U|INT|UINT)\d/.test(dtype)?'integer':'float';
export function appendModelFacts(item,row){
 const f=row.facts;if(!f){item.append(node('p','Detailed inventory not recorded. Open the inspection evidence for the available scope.'));return;}
 const view=modelPresentation(row),graph=view.graph,scope=node('p',view.scope);scope.className='entry-inventory-scope';item.append(scope);
 const facts=node('dl');facts.className='entry-model-facts';
 for(const [label,value]of view.facts){const group=node('div');group.append(node('dt',label),node('dd',value));facts.append(group);}
 item.append(facts);
 if(view.note){const note=node('p',view.note);note.className='entry-inventory-note';item.append(note);}
 const tasks=view.tasks;
 if(!tasks.length){const note=node('p','Task not recorded');note.className='entry-inventory-note';item.append(note);}
 for(const task of tasks.filter((t,i,all)=>all.findIndex(x=>x.task===t.task&&x.basis===t.basis)===i)){
  const line=node('div'),badge=node('span',task.basis==='inferred'?'Inferred task':'Declared task');badge.className='entry-task-badge';badge.dataset.basis=task.basis;line.className='entry-task';
  line.append(badge,document.createTextNode(' '+(task.declared_task||task.task)));
  if(task.normalization)line.append(node('small',`${task.declared_task} + recorded image input`));
  if(task.basis==='inferred'){
   const details=node('details');details.append(node('summary','Why this estimate?'),node('p',`${task.inputs.map(shape).join(', ')} → ${task.outputs.map(shape).join(', ')}. ${task.reason}`));line.append(details);
  }
  item.append(line);
 }
 const {parts,total}=view;if(!total)return;
 const caption=node('p',view.caption);caption.className='entry-composition-caption';
 const strip=node('div'),legend=node('p');strip.className='entry-operator-glyph';strip.setAttribute('role','img');strip.setAttribute('aria-label',caption.textContent+': '+parts.map(([label,count])=>`${label} ${count} of ${total}`).join(', '));legend.className='entry-operator-legend';
 for(const [label,count]of parts){
  const segment=node('span'),key=node('span'),swatch=node('i');
  for(const mark of [segment,swatch]){if(graph)mark.dataset.opFamily=operatorFamily(label);else mark.dataset.inventoryTone=label==='Other'?'other':tone(label);}
  segment.style.width=`${100*count/total}%`;segment.title=`${label}: ${count.toLocaleString()} of ${total.toLocaleString()} (${(100*count/total).toFixed(1)}%)`;
  swatch.setAttribute('aria-hidden','true');key.append(swatch,document.createTextNode(`${label} ×${count.toLocaleString()}`));key.title=graph?OPERATOR_FAMILIES[operatorFamily(label)]:`${count.toLocaleString()} recorded tensors; not a share of parameter values or bytes`;
  strip.append(segment);legend.append(key);
 }
 item.append(caption,strip,legend);
}
