import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { DOCUMENTATION_GROUPS, DOCUMENTATION_PAGES } from '../web/guides/docs-catalog.js';

const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
export function plainText(html) {
  return html.replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, '').replace(/<[^>]+>/g, ' ')
    .replace(/&#(x[\da-f]+|\d+);/gi, (_, n) => String.fromCodePoint(n[0].toLowerCase() === 'x' ? parseInt(n.slice(1), 16) : Number(n)))
    .replace(/&(amp|lt|gt|quot|apos|nbsp);/g, (_, n) => ({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",nbsp:' '}[n]))
    .replace(/\s+/g, ' ').trim();
}
function sectionsFor(main) {
  const ids = new Set([...main.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
  const headings = [];
  const content = main.replace(/<h([23])\b([^>]*)>([\s\S]*?)<\/h\1>/gi, (_, level, attrs, body) => {
    const title = plainText(body);
    if (!title) return `<h${level}${attrs}>${body}</h${level}>`;
    let id = attrs.match(/\bid="([^"]+)"/)?.[1];
    if (!id) {
      const stem = title.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '') || 'section';
      id = stem; let suffix = 2; while (ids.has(id)) id = `${stem}-${suffix++}`;
      ids.add(id); attrs += ` id="${esc(id)}"`;
    }
    headings.push({level:Number(level), id, title});
    return `<h${level}${attrs}>${body}<a class="docs-permalink" href="#${esc(id)}" aria-label="Link to ${esc(title)}"><span aria-hidden="true" class="docs-anchor-symbol"></span></a></h${level}>`;
  });
  return { content, headings };
}
function navigation(current) {
  return DOCUMENTATION_GROUPS.map(([id, title], i) => `<section class="docs-nav-group"><h2><span>${String(i+1).padStart(2,'0')}</span> ${esc(title)}</h2><ul>${DOCUMENTATION_PAGES.filter(p => p.group === id).map(p => `<li><a href="${p.path}"${p.path === current.path ? ' aria-current="page"' : ''}>${esc(p.title)}</a></li>`).join('')}</ul></section>`).join('');
}
export async function buildDocumentation({root, dist, buildMetadata, packageVersion}) {
  const records = [], sources = [];
  for (const [index, page] of DOCUMENTATION_PAGES.entries()) {
    const source = `web${page.path}index.html`;
    const raw = await readFile(path.join(root, source), 'utf8');
    const mainMatch = raw.match(/<main\b([^>]*)>([\s\S]*?)<\/main>/i);
    if (!mainMatch || [...raw.matchAll(/<main\b/g)].length !== 1) throw new Error(`Documentation requires one main: ${source}`);
    const sectioned = sectionsFor(mainMatch[2]);
    const headings = sectioned.headings;
    const content = page.path.includes("/evidence-ir/standards/") || page.path.includes("/evidence-ir/compatibility/") ? sectioned.content : sectioned.content.replace(/<table\b[\s\S]*?<\/table>/gi, table => `<div class="docs-table-scroll" tabindex="0" role="region" aria-label="Scrollable reference table">${table}</div>`);
    const group = DOCUMENTATION_GROUPS.find(([id]) => id === page.group)[1];
    const title = plainText(content.match(/<h1\b[^>]*>([\s\S]*?)<\/h1>/i)?.[1] || page.title);
    const sourceHash = createHash('sha256').update(raw).digest('hex');
    sources.push({path:page.path, source, sha256:sourceHash});
    const chunks = content.split(/(?=<h[23]\b)/i);
    for (const [n, chunk] of chunks.entries()) {
      const heading = n ? headings[n-1] : null;
      const text = plainText(chunk.replace(/<a class="docs-permalink"[\s\S]*?<\/a>/g, ''));
      if (text) records.push({url:page.path + (heading ? `#${heading.id}` : ''), page:page.title, title:heading?.title || title, group, keywords:page.keywords, text, excerpt:plainText(chunk.replace(/<(pre|table)\b[\s\S]*?<\/\1>/gi,'').replace(/<a class="docs-permalink"[\s\S]*?<\/a>/g,''))});
    }
    const head = raw.slice(0, raw.indexOf('</head>')).replace(/<link\b[^>]*href="[^"]*docs\.css"[^>]*>/g,'');
    const tail = raw.slice(raw.indexOf('</main>')+7).replace(/<\/body>[\s\S]*/i,'').replace(/^\s*<\/div>/,'').replace(/<footer\b[\s\S]*?<\/footer>/gi,'');
    const bodyClass = raw.match(/<body\b[^>]*class="([^"]*)"/i)?.[1] || '';
    const previous = DOCUMENTATION_PAGES[index-1], next = DOCUMENTATION_PAGES[index+1];
    const footerLink = (p, label) => p ? `<a href="${p.path}"><small>${label}</small>${esc(p.title)}</a>` : '<span></span>';
    const mainAttrs = mainMatch[1].replace(/\s+id="[^"]*"/g,'');
    const html = `${head}${head.includes("/lib/theme-ui.js") ? "" : '<script src="/web/lib/theme-ui.js"></script>'}<link rel="stylesheet" href="/guides/docs.css"><script type="module" src="/guides/docs.js"></script></head>
<body class="docs-page ${esc(bodyClass)}"><a class="docs-skip" href="#main">Skip to content</a>
<header class="docs-header"><a class="docs-brand" href="/guides/">DEEPBOM <span>Docs</span></a><nav aria-label="Main navigation"><a href="/">Workspace</a><a href="/about/">About</a><a href="/get-started/">Get started</a><a href="/guides/" aria-current="location">Docs</a><a href="/evaluate/">For reviewers</a></nav><button type="button" class="docs-search-open" hidden>Search docs <kbd>/</kbd></button></header>
<div class="docs-layout"><aside class="docs-sidebar"><details class="docs-menu" open><summary>Documentation contents</summary><div class="docs-edition"><a href="/guides/reference/versions/">Current web documentation</a><span>Source ${esc(packageVersion)} · build ${esc(buildMetadata.bundleContentSha256.slice(0,10))}</span></div><nav aria-label="Documentation">${navigation(page)}</nav><a class="docs-setup-link" href="/get-started/">Install or connect DEEPBOM ↗</a></details></aside>
<div class="docs-reading"><nav class="docs-breadcrumb" aria-label="Breadcrumb"><a href="/guides/">Docs</a><span>/</span><span>${esc(group)}</span>${page.path !== '/guides/' ? `<span>/</span><span aria-current="page">${esc(page.title)}</span>` : ''}</nav>
<main${mainAttrs} id="main" tabindex="-1">${content}</main>
<nav class="docs-pagination" aria-label="Previous and next document">${footerLink(previous,'← Previous')}${footerLink(next,'Next →')}</nav>
<footer class="docs-footer"><p>Current web build · <a href="/guides/reference/versions/">Version scope</a> · <a href="/guides/sources.json">Document source digests</a> · <a href="/terms">Licenses &amp; notices</a></p><p>Static artifact evidence retains its assumptions, missing evidence and coverage. <a href="/guides/reference/conformance/">Read the validation contract.</a></p></footer></div>
<aside class="docs-toc"><nav aria-label="On this page"><p>On this page</p><ol>${headings.filter(h=>h.level===2).map(h=>`<li><a href="#${esc(h.id)}">${esc(h.title)}</a></li>`).join('')}</ol><a href="#main" class="docs-top">Back to top ↑</a></nav></aside></div>
${tail}
<dialog class="docs-search-dialog" id="docs-search-dialog" aria-labelledby="docs-search-title"><div class="docs-search-heading"><h2 id="docs-search-title">Search documentation</h2><button type="button" id="docs-search-close" aria-label="Close documentation search">Close ×</button></div><label for="docs-search-input">Search pages, concepts and commands</label><input type="search" id="docs-search-input" autocomplete="off" placeholder="SPDX, MACs, quantization…"><p id="docs-search-status" role="status" aria-live="polite">Search runs locally in your browser.</p><ol id="docs-search-results"></ol></dialog>
</body></html>`;
    await mkdir(path.join(dist, page.path.slice(1)), {recursive:true});
    await writeFile(path.join(dist, page.path.slice(1), 'index.html'), html);
  }
  await writeFile(path.join(dist,'guides/search-index.json'), JSON.stringify({schema:'deepbom.documentation_search.v1',records})+'\n');
  await writeFile(path.join(dist,'guides/sources.json'), JSON.stringify({schema:'deepbom.documentation_sources.v1',package_version:packageVersion,bundle_sha256:buildMetadata.bundleContentSha256,scope:'Current web documentation; not an archive of published package documentation.',generator:{path:"scripts/build-documentation.mjs",sha256:createHash("sha256").update(await readFile(path.join(root,"scripts/build-documentation.mjs"))).digest("hex")},pages:sources},null,2)+'\n');
  console.log(`Documentation: ${sources.length} static pages, ${records.length} searchable sections.`);
}
