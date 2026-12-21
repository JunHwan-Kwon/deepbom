import {tasksForEntry} from './model-task.js';
import {operatorFamily,OPERATOR_FAMILIES} from './operator-family.js';
const inventoryTone=dtype=>/^(BF16|BFLOAT16|F16|FLOAT16)$/.test(dtype)?'half':/^(F8|FLOAT8|Q|IQ)/.test(dtype)?'compact':/^(I|U|INT|UINT)\d/.test(dtype)?'integer':'float';
export function compositionSegments(view){
 return view.parts.map(([label,count])=>({label,count,percent:100*count/view.total,
  attribute:view.graph?'data-op-family':'data-inventory-tone',
  tone:view.graph?operatorFamily(label):label==='Other'?'other':inventoryTone(label),
  family:view.graph?OPERATOR_FAMILIES[operatorFamily(label)]:'Recorded tensors; not parameter values or bytes'}));
}

export function modelPagePath(repository) {
  if(!/^[a-zA-Z0-9][a-zA-Z0-9._-]*\/[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(repository))throw Error('Invalid model repository');
  return '/models/'+repository.toLowerCase()+'/';
}
export const modelFormat=value=>({weights:'Format not recorded',safetensors:'SafeTensors',gguf:'GGUF',onnx:'ONNX',tflite:'TFLite'})[value]||value;
export const modelShape=t=>'['+(t.shape?.map(v=>v??'?').join(' × ')??'shape unavailable')+']';
export const modelSize=bytes=>bytes==null?'Not recorded':bytes>=1073741824?`${(bytes/1073741824).toFixed(2)} GiB`:`${(bytes/1048576).toFixed(2)} MiB`;
export function modelPresentation(row) {
  const f=row.facts||{},graph=f.operator_count!=null;
  const facts=[[f.file_count>1?'Selected files total':'File size',modelSize(f.bytes)],['Stored types',f.dtypes?.join(' / ')||'Not recorded'],['Recorded tensors',f.tensor_count==null?'Not recorded':f.tensor_count.toLocaleString('en-US')],['Declared license',row.license||'Not recorded']];
  if(graph&&f.inputs?.length)facts.push(['Inputs',f.inputs.map(modelShape).join(', ')]);
  if(f.declared_architecture?.length)facts.push(['Declared architecture',f.declared_architecture.join(' / ')]);
  const inventory=(graph?f.operators:f.dtype_inventory)||[],sorted=inventory.slice().sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])),total=sorted.reduce((n,[,c])=>n+c,0),parts=sorted.slice(0,5),rest=sorted.slice(5).reduce((n,[,c])=>n+c,0);
  if(rest)parts.push(['Other',rest]);
  return {graph,facts,inventory,parts,total,tasks:tasksForEntry(row),
    indexable:Number.isSafeInteger(f.tensor_count)&&f.tensor_count>0&&!!f.dtypes?.length&&!!row.revision,
    scope:graph?`Execution graph · ${f.operator_count.toLocaleString('en-US')} operators`:f.tensor_count==null?'Metadata only · tensor inventory not recorded':'Weight inventory · no stored execution graph',
    note:f.file_count>1?`${f.file_count} selected files · combined inventory; may include separate components or variants.`:null,
    caption:graph?'Operator composition · by count':'Storage composition · by tensor count'};
}
