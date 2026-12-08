const UNKNOWN = /^(?:unknown|unbound|not[_ -]?(?:assessed|declared|embedded|available)|n\/a|none)$/i;

function boundedText(value, maximum) {
  const text = String(value ?? "").replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, " ").trim();
  return !text || UNKNOWN.test(text) ? "" : text.slice(0, maximum);
}

export function artifactComponentMetadata(analysis = {}) {
  const metadata = analysis.metadata_presence || {};
  const description = boundedText(
    metadata.metadata_model_description || metadata.description || metadata.model_doc_string,
    16_384,
  );
  const author = boundedText(metadata.metadata_author, 1_024);
  const license = boundedText(metadata.metadata_license, 4_096);
  const refs=[];
  for(const row of metadata.metadata_properties||[]){
    const type={'general.url':'website','general.repo_url':'vcs','general.source.url':'other'}[row.key];
    if(!type||typeof row.value!=='string'||row.scope!=='GGUF.metadata')continue;
    try{if(!['http:','https:'].includes(new URL(row.value).protocol))continue;}catch{continue;}
    refs.push({type,url:row.value,comment:`Serialized ${row.key} declaration; ownership and contents are not verified.`});
  }
  return {
    ...(refs.length?{externalReferences:refs}:{}),
    ...(description ? { description } : {}),
    ...(author ? { authors: [{ name: author }] } : {}),
    ...(license ? { licenses: [{ license: { name: license } }] } : {}),
  };
}

export function artifactModelParameters(analysis={}){
 const row=(analysis.metadata_presence?.metadata_properties||[]).find(r=>r.scope==='GGUF.metadata'&&r.key==='general.architecture'&&typeof r.value==='string'&&r.value.trim());
 return row?{modelArchitecture:row.value}:{};
}
