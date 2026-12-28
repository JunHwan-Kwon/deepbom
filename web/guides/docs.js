const menu = document.querySelector('.docs-menu');
const media = matchMedia('(max-width:760px)');
const syncMenu = () => { menu.open = !media.matches; };
syncMenu(); media.addEventListener('change', syncMenu);
menu.addEventListener('toggle', () => { if (!media.matches && !menu.open) menu.open = true; });

// Add horizontal table containment without disturbing explorer-owned scroll regions.
for (const table of document.querySelectorAll('main table')) {
  if (table.closest('.table-scroll,.table-wrap,.table-container,.docs-table-scroll')) continue;
  const wrap = document.createElement('div'); wrap.className = 'docs-table-scroll';
  wrap.tabIndex = 0; wrap.setAttribute('role','region'); wrap.setAttribute('aria-label','Scrollable reference table');
  table.before(wrap); wrap.append(table);
}
const tocLinks = [...document.querySelectorAll('.docs-toc a[href^="#"]')].filter(a=>a.hash !== '#main');
const headings = tocLinks.map(a=>document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
let ticking = false;
const updateToc = () => {
  let current = headings[0]; for (const h of headings) { if (h.getBoundingClientRect().top <= 130) current = h; }
  for (const a of tocLinks) { if (a.hash === `#${current?.id}`) a.setAttribute('aria-current','location'); else a.removeAttribute('aria-current'); }
  ticking = false;
};
addEventListener('scroll',()=>{ if (!ticking) { ticking=true; requestAnimationFrame(updateToc); } },{passive:true}); updateToc();

const dialog = document.getElementById('docs-search-dialog'), open = document.querySelector('.docs-search-open');
const input = document.getElementById('docs-search-input'), status = document.getElementById('docs-search-status');
const results = document.getElementById('docs-search-results');
let indexPromise, revision = 0;
const loadIndex = () => indexPromise ||= fetch('/guides/search-index.json').then(async r => {
  if (!r.ok) throw new Error('Could not load index');
  const value = await r.json(); if (value.schema !== 'deepbom.documentation_search.v1' || !Array.isArray(value.records)) throw new Error('Invalid index');
  return value.records.map(row=>({...row, haystack:`${row.page} ${row.title} ${row.keywords} ${row.text}`.normalize('NFKC').toLowerCase()}));
}).catch(error=>{indexPromise=null;throw error;});
const showSearch = () => { if (document.querySelector('dialog[open]')) return; dialog.showModal(); input.focus(); };
open.hidden=false; open.addEventListener('click',showSearch);
document.getElementById('docs-search-close').addEventListener('click',()=>dialog.close());
dialog.addEventListener('close',()=>open.focus());
// Search inputs consume Escape to clear their value in Chromium. Close the
// containing modal explicitly so one Escape consistently returns to the page.
dialog.addEventListener('keydown',e=>{if(e.key==='Escape'){e.preventDefault();dialog.close();}});
addEventListener('keydown',e=>{
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.key !== '/' || e.target.closest('input,textarea,select,[contenteditable="true"]') || document.querySelector('dialog[open]')) return;
  e.preventDefault();showSearch();
});
input.addEventListener('input',async()=>{
  const request = ++revision;
  const query = input.value.normalize('NFKC').trim().toLowerCase();
  results.replaceChildren();
  if (!query) { status.textContent='Search runs locally in your browser.'; return; }
  status.textContent='Searching…';
  try {
    const records = await loadIndex(); if (request !== revision) return;
    const terms = query.split(/\s+/).filter(Boolean);
    const matches = records.filter(r=>terms.every(t=>r.haystack.includes(t))).map(r=>({r,score:terms.reduce((s,t)=>s+(r.title.toLowerCase().includes(t)?8:0)+(r.page.toLowerCase().includes(t)?4:0),0)})).sort((a,b)=>b.score-a.score);
    for (const {r} of matches.slice(0,20)) {
      const url = new URL(r.url,location.origin); if (url.origin!==location.origin || !url.pathname.startsWith('/guides/')) continue;
      const li=document.createElement('li'),link=document.createElement('a'),meta=document.createElement('small'),title=document.createElement('strong'),snippet=document.createElement('p');
      link.href=url.href; meta.textContent=`${r.group} / ${r.page}`; title.textContent=r.title;
      const prose=r.excerpt||r.text,sentences=prose.match(/[^.!?]+[.!?]?(?:\s|$)/g)||[prose],sentence=(sentences.find(s=>terms.some(t=>s.toLowerCase().includes(t)))||sentences[0]).trim();
      snippet.textContent=sentence.length>230?sentence.slice(0,230).replace(/\s+\S*$/,'')+'…':sentence;
      link.append(meta,title,snippet);li.append(link);results.append(li);
      link.addEventListener('click',()=>dialog.close());
    }
    status.textContent=matches.length ? `${matches.length} matching sections${matches.length>20?'; showing the first 20. Refine your search.':'.'}` : 'No matching sections. Try a format, command or evidence term.';
  } catch { if(request===revision)status.textContent='Search could not load. Retry or use the documentation contents.'; }
});
