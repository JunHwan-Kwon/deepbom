// One social-card contract for authored pages and generated documentation/models.
const escape = s => s.replaceAll('&','&amp;').replaceAll('"','&quot;');
export function standardizeSocialMetadata(html,{canonicalFallback}={}) {
 const canonical = html.match(/<link\b[^>]*rel="canonical"[^>]*href="([^"]+)"/i)?.[1] || canonicalFallback;
 if (!canonical?.startsWith('https://deepbom.org/')) return html.replace(/^[ \t]+$/gm,'');
 const title = html.match(/<title>([\s\S]*?)<\/title>/i)?.[1] || 'DEEPBOM';
 const description = html.match(/<meta\b[^>]*name="description"[^>]*content="([^"]*)"/i)?.[1] || '';
 const kind = canonical.includes('/evaluate/regulatory/') ? 'regulatory' : /\/(?:lineage|families)\//.test(canonical) ? 'lineage' : canonical.includes('/receipts/') ? 'receipt' : canonical.includes('/request/') ? 'request' : canonical.includes('/diff/') ? 'compare' : /\/examples?\//.test(canonical) ? 'review' : 'model-evidence';
 const image = `https://deepbom.org/web/share-${kind}.png`;
 const alt = kind === 'regulatory' ? 'DEEPBOM — Technical evidence for regulatory review' : kind === 'review' ? 'DEEPBOM — A reviewable record of what changed' : 'DEEPBOM — What changed between the model you validated and the one you ship?';
 const tags = {'og:type':'website','og:title':title,'og:description':description,'og:url':canonical,'og:site_name':'DEEPBOM','og:image':image,'og:image:width':'1200','og:image:height':'630','og:image:alt':alt,'twitter:card':'summary_large_image','twitter:title':title,'twitter:description':description,'twitter:image':image,'twitter:image:alt':alt};
 for (const [key,value] of Object.entries(tags)) {
  const pattern = new RegExp(`<meta\\b(?=[^>]*(?:property|name)="${key}")[^>]*>`, 'gi');
  if (key === 'og:type' && pattern.test(html)) continue;
  html = html.replace(pattern,'');
  html = html.replace('</head>',`<meta ${key.startsWith('og:')?'property':'name'}="${key}" content="${escape(value.replaceAll('&amp;','&'))}" />\n</head>`);
 }
 return html.replace(/^[ \t]+$/gm,'');
}
