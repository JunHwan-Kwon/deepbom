// Task declarations remain source facts. Normalization and shape estimates have
// separate provenance and never become declarations in a BOM or model card.
const aliases = {
  'face-detection':'face-detection', classification:'classification', classifier:'classification', classifiers:'classification',
  detection:'object-detection', detector:'object-detection', detectors:'object-detection',
  segmentation:'image-segmentation', segmenter:'image-segmentation',
  embedding:'feature-extraction', embeddings:'feature-extraction', asr:'automatic-speech-recognition',
  vlm:'vision-language', vla:'vision-language-action',
};
const names = new Set(['image-classification','text-classification','token-classification','zero-shot-classification','zero-shot-image-classification','image-segmentation','object-detection','text-generation','text2text-generation','feature-extraction','image-feature-extraction','sentence-similarity','automatic-speech-recognition','audio-classification','text-to-speech','text-to-audio','image-to-image','image-text-to-text','image-to-text','text-to-image','question-answering','any-to-any','fill-mask','mask-generation','depth-estimation','voice-activity-detection','keypoint-detection','audio-text-to-text','robotics','vision-language','vision-language-action','video-text-to-text','visual-question-answering']);
export function canonicalTask(value) {
  const token=String(value||'').normalize('NFKC').toLowerCase().trim().replace(/\s+/g,'-');
  return Object.hasOwn(aliases,token)?aliases[token]:names.has(token)?token:null;
}
export function graphInterfaces(graph) {
  const ports=new Map();
  for(const n of graph?.nodes||[])for(const t of [...n.inputs,...n.outputs])if(!ports.has(t.tensor))ports.set(t.tensor,t);
  const get=ids=>(ids||[]).map(id=>ports.get(id)).filter(Boolean).map(t=>({tensor:t.tensor,shape:t.shape,dtype:t.dtype}));
  return {inputs:get(graph?.inputs),outputs:get(graph?.outputs)};
}
function imageLayout(t) {
  const s=t.shape;if(s?.length!==4)return null;
  const spatial=d=>Number.isSafeInteger(d)&&d>=8;
  const channel=d=>[1,3,4].includes(d);
  const nchw=channel(s[1])&&spatial(s[2])&&spatial(s[3]);
  const nhwc=channel(s[3])&&spatial(s[1])&&spatial(s[2]);
  return nchw!==nhwc?(nchw?'NCHW':'NHWC'):null;
}
export function taskEvidenceForGraph(graph,declarations=[]) {
  const {inputs,outputs}=graphInterfaces(graph),image=inputs.length===1&&imageLayout(inputs[0]);
  const evidence=declarations.map(d=>{
    const declared=canonicalTask(d.task)||d.task,normalized=declared==='classification'&&image;
    return {...d,task:normalized?'image-classification':declared,basis:'declared',declared_task:d.task,
      ...(normalized?{normalization:'classification + recorded image input',input:inputs[0],layout:image}:{} )};
  });
  // A shape estimate is a discovery hint, not a statement of intended use.
  // Do not infer language generation, segmentation or detection from ambiguous
  // embeddings, heatmaps or arbitrary multi-output tensors.
  if(!evidence.length&&image&&outputs.length===1){
    const shape=outputs[0].shape,vector=shape?.length===2&&Number.isSafeInteger(shape[1])&&shape[1]>1;
    const sameBatch=inputs[0].shape[0]==null||shape?.[0]==null||inputs[0].shape[0]===shape[0];
    if(vector&&sameBatch)evidence.push({task:'image-classification',basis:'inferred',rule:'image-input-score-vector.v1',
      inputs,outputs,layout:image,reason:'One image-shaped input and one output vector per image; an embedding model can have the same shapes.'});
  }
  return evidence;
}
export function tasksForEntry(entry) {
  return entry.facts?.tasks ?? (entry.facts?.declared_tasks||[]).map(task=>({task:canonicalTask(task)||task,basis:'declared',declared_task:task}));
}
export function matchingTasks(entry,filter) {
  return tasksForEntry(entry).filter(t=>(filter.basis!=='declared'||t.basis==='declared')&&
    (t.task===filter.value||(filter.value==='vision-language'&&['image-text-to-text','video-text-to-text','image-to-text','visual-question-answering'].includes(t.task))||(filter.value==='object-detection'&&t.task==='face-detection')||(filter.value==='classification'&&t.task.endsWith('-classification'))));
}
