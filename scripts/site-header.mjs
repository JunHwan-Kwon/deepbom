// Static first: crawlers and first paint receive the same links as the app.
const links=[['/','Compare'],['/lineage/','Lineage'],['/receipts/','Receipts'],['/models/','Library'],['/guides/','Docs'],['/evaluate/','For reviewers']];
export function standardizeSiteHeader(html){
 const canonical=html.match(/<link\b[^>]*rel="canonical"[^>]*href="https:\/\/deepbom.org([^"?#]*)/i)?.[1]||'';
 return html.replace(/<header\b[^>]*>[\s\S]*?<\/header>/i,header=>{
  if(!header.includes('aria-label="Main navigation"'))return header;
  header=header.replace(/(<nav\b[^>]*aria-label="Main navigation"[^>]*>)[\s\S]*?<\/nav>/,(_,open)=>open+links.map(([url,label])=>`<a href="${url}"${canonical===url||url!=='/'&&canonical.startsWith(url)?' aria-current="page"':''}>${label}</a>`).join('')+'</nav>');
  header=header.replace(/(<a\b[^>]*class="[^"]*\b(?:brand|docs-brand)\b[^"]*"[^>]*>)([\s\S]*?)(<\/a>)/,(_,open,body,close)=>open+(body.includes('<img')?body:'<img src="/chatgpt/deepbom-app-icon.svg" width="30" height="30" alt="">'+body)+close);
  if(!header.includes('id="themeToggle"'))header=header.replace('</header>','<button id="themeToggle" type="button" class="shared-theme-toggle"><span id="themeToggleLabel">Theme</span></button></header>');
  if(!header.includes('id="authOpen"')&&!header.includes('site-account-link'))header=header.replace('</header>','<a href="/#account" class="site-account-link" aria-label="Account"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="8" r="3"/><path d="M5 21v-2a7 7 0 0 1 14 0v2"/></svg><span>Account</span></a></header>');
  if(!/<header\b[^>]*class="[^"]*\bsite-header\b/.test(header))header=header.replace(/<header\b([^>]*)>/,(_,attrs)=>'<header'+(attrs.includes('class=')?attrs.replace(/class="([^"]*)"/,'class="$1 site-header"'):attrs+' class="site-header"')+'>');
  return header;
 });
}
