// Word-prefix matching keeps model families discoverable; parameter sizes match exactly.
const words = value => String(value || '').normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+(?:\.[\p{L}\p{N}]+)*/gu) || [];
export function matchesModelQuery(value, query) {
  const terms = words(query), tokens = words(value);
  return terms.every(term => tokens.some(token => /^\d+(?:\.\d+)?[bmk]$/.test(term) ? token === term : token.startsWith(term)));
}

// Suggestions are an explicit recovery action, never a relaxed search result.
export function suggestModelQueries(entries, query, limit=3) {
  const terms=words(query).filter(t=>!/^\d+(?:\.\d+)?[bmk]$/.test(t));
  if(!terms.length)return [];
  const oneEdit=(a,b)=>{
    if(a.length<4||Math.abs(a.length-b.length)>1)return false;
    let i=0,j=0,edits=0;
    while(i<a.length&&j<b.length){if(a[i]===b[j]){i++;j++;continue;}if(++edits>1)return false;if(a.length>=b.length)i++;if(b.length>=a.length)j++;}
    return edits+(a.length-i)+(b.length-j)<=1;
  };
  // Family tokens commonly end in a version (mobilenetv2). Compare the
  // alphabetic family stem as well as the complete token; never fuzz sizes.
  const near=(term,token)=>oneEdit(term,token)||(/^[a-z]+$/.test(term)&&oneEdit(term,token.match(/^[a-z]+/)?.[0]?.replace(/v$/, '')||''));
  const best=new Map();
  for(const entry of entries){
    if(entry.kind==='guide')continue;
    const tokens=words(entry.title),score=terms.reduce((sum,term)=>sum+Math.max(0,...tokens.map(t=>t===term?3:t.startsWith(term)?2:near(term,t)?1:0)),0);
    if(score<terms.length||!terms.every(term=>tokens.some(t=>t.startsWith(term)||near(term,t))))continue;
    if(!best.has(entry.title)||score>best.get(entry.title).score)best.set(entry.title,{title:entry.title,score});
  }
  return [...best.values()].sort((a,b)=>b.score-a.score||a.title.localeCompare(b.title)).slice(0,limit).map(row=>row.title);
}
