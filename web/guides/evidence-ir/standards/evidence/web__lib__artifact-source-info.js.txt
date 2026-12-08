// Retain serialized origin statements without promoting model names to producers.
export function artifactSourceInfo(envelope){
 const source=envelope.metadata||{},declarations={};
 if(envelope.identity.format==='gguf'){
  // The normalized legacy producer_name can come from general.name, which is a
  // model name, not a producer. Keep original GGUF origin keys and their roles.
  for(const row of source.metadata_properties||[])if(['general.author','general.url','general.repo_url','general.source.url'].includes(row.key)&&row.scope==='GGUF.metadata')declarations[row.key]=row.value;
 }else{
  for(const key of ['producer_name','producer_version','model_domain'])if(source[key]!==null&&source[key]!==undefined&&source[key]!=='')declarations[key]=source[key];
 }
 return Object.keys(declarations).length?`Serialized artifact origin declarations (not independently verified): ${JSON.stringify(declarations)}`:null;
}
