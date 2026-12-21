import {tasksForEntry} from './model-task.js';
import {operatorFamily,OPERATOR_FAMILIES} from './operator-family.js';
const node=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
const shape=t=>'['+(t.shape?.map(v=>v??'?').join(' × ')??'shape unavailable')+']';
const size=bytes=>bytes==null?'Not recorded':bytes>=1073741824?`${(bytes/1073741824).toFixed(2)} GiB`:`${(bytes/1048576).toFixed(2)} MiB`;
const tone=dtype=>/^(BF16|BFLOAT16|F16|FLOAT16)$/.test(dtype)?'half':/^(F8|FLOAT8|Q|IQ)/.test(dtype)?'compact':/^(I|U|INT|UINT)\d/.test(dtype)?'integer':'float';
export function appendModelFacts(item,row){
 const f=row.facts;if(!f){item.append(node('p','Detailed inventory not recorded. Open the inspection evidence for the available scope.'));return;}
 const graph=f.operator_count!=null,scope=node('p',graph?`Execution graph · ${f.operator_count.toLocaleString()} operators`:f.tensor_count==null?'Metadata only · tensor inventory not recorded':'Weight inventory · no stored execution graph');scope.className='entry-inventory-scope';item.append(scope);
 const facts=node('dl');facts.className='entry-model-facts';
 const add=(label,value)=>{const group=node('div');group.append(node('dt',label),node('dd',value));facts.append(group);};
 add(f.file_count>1?'Selected files total':'File size',size(f.bytes));add('Stored types',f.dtypes?.join(' / ')||'Not recorded');
 add('Recorded tensors',f.tensor_count==null?'Not recorded':f.tensor_count.toLocaleString());add('Declared license',row.license||'Not recorded');
 if(graph&&f.inputs?.length)add('Inputs',f.inputs.map(shape).join(', '));
 if(f.declared_architecture?.length)add('Declared architecture',f.declared_architecture.join(' / '));
 item.append(facts);
 if(f.file_count>1){const note=node('p',`${f.file_count} selected files · combined inventory; may include separate components or variants.`);note.className='entry-inventory-note';item.append(note);}
 const tasks=tasksForEntry(row);
 if(!tasks.length){const note=node('p','Task not recorded');note.className='entry-inventory-note';item.append(note);}
 for(const task of tasks.filter((t,i,all)=>all.findIndex(x=>x.task===t.task&&x.basis===t.basis)===i)){
  const line=node('div'),badge=node('span',task.basis==='inferred'?'Inferred task':'Declared task');badge.className='entry-task-badge';badge.dataset.basis=task.basis;line.className='entry-task';
  line.append(badge,document.createTextNode(' '+task.task));
  if(task.normalization)line.append(node('small',`${task.declared_task} + recorded image input`));
  if(task.basis==='inferred'){
   const details=node('details');details.append(node('summary','Why this estimate?'),node('p',`${task.inputs.map(shape).join(', ')} → ${task.outputs.map(shape).join(', ')}. ${task.reason}`));line.append(details);
  }
  item.append(line);
 }
 const inventory=graph?f.operators:f.dtype_inventory;if(!inventory?.length)return;
 const sorted=inventory.slice().sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])),total=sorted.reduce((n,[,count])=>n+count,0);if(!total)return;
 const parts=sorted.slice(0,5),rest=sorted.slice(5).reduce((n,[,count])=>n+count,0);if(rest)parts.push(['Other',rest]);
 const caption=node('p',graph?'Operator composition · by count':'Storage composition · by tensor count');caption.className='entry-composition-caption';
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
