// Word-prefix matching keeps model families discoverable; parameter sizes match exactly.
const words = value => String(value || '').normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+(?:\.[\p{L}\p{N}]+)*/gu) || [];
export function matchesModelQuery(value, query) {
  const terms = words(query), tokens = words(value);
  return terms.every(term => tokens.some(token => /^\d+(?:\.\d+)?[bmk]$/.test(term) ? token === term : token.startsWith(term)));
}
