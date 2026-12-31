export function mountSiteNavigation(){
 const header=document.querySelector('body>header');header?.classList.add('site-header');
 for(const table of document.querySelectorAll('main table')){
  const heads=[...table.querySelectorAll('tr:first-child th')];if(heads.length<2)continue;
  table.dataset.mobileLabels='true';for(const row of table.querySelectorAll('tbody tr'))[...row.children].forEach((cell,i)=>{if(cell.tagName==='TD'&&heads[i]&&!cell.hasAttribute('data-label'))cell.dataset.label=heads[i].textContent.trim();});
 }

 const nav=document.querySelector('header nav[aria-label="Main navigation"]');
 if(!nav||nav.dataset.collapsible)return;
 if(!nav.querySelector('a[href="/evaluate/"]')){const a=document.createElement('a');a.href='/evaluate/';a.textContent='For reviewers';nav.append(a);}
 const brand=document.querySelector('header .brand,header .docs-brand');if(brand&&!brand.querySelector('img')){const icon=document.createElement('img');icon.src='/chatgpt/deepbom-app-icon.svg';icon.width=icon.height=30;icon.alt='';icon.style.verticalAlign='middle';icon.style.marginRight='8px';brand.prepend(icon);}
 for(const a of nav.querySelectorAll('a')){if(a.getAttribute('href')==='/evaluate/'&&location.pathname.startsWith('/evaluate/'))a.setAttribute('aria-current','location');}
 const button=document.createElement('button');button.type='button';button.className='site-menu-toggle';button.textContent='Menu';
 nav.id||='siteNavigation';button.setAttribute('aria-controls',nav.id);button.setAttribute('aria-expanded','false');
 const theme=document.getElementById('themeToggle');if(theme){theme.className='shared-theme-toggle';nav.after(theme);}
 if(!document.getElementById('authOpen')&&!document.querySelector('header .site-account-link')){const account=document.createElement('a');account.href='/#account';account.className='site-account-link';const label=document.createElement('span');label.textContent='Account';const icon=document.createElementNS('http://www.w3.org/2000/svg','svg');icon.setAttribute('viewBox','0 0 24 24');icon.setAttribute('aria-hidden','true');icon.innerHTML='<circle cx="12" cy="8" r="3"/><path d="M5 21v-2a7 7 0 0 1 14 0v2"/>';account.append(icon,label);account.setAttribute('aria-label','Account');account.title='Sign in or manage your DEEPBOM account';(theme||nav).after(account);}
 nav.before(button);nav.dataset.collapsible='true';
 const set=open=>{button.setAttribute('aria-expanded',String(open));nav.dataset.open=String(open);};
 button.addEventListener('click',()=>set(button.getAttribute('aria-expanded')!=='true'));
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&button.getAttribute('aria-expanded')==='true'){set(false);button.focus();}});
 document.addEventListener('click',e=>{if(!nav.contains(e.target)&&!button.contains(e.target))set(false);});
 nav.addEventListener('click',e=>{if(e.target.closest('a'))set(false);});
}

if(typeof document!=='undefined'){if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',mountSiteNavigation,{once:true});else mountSiteNavigation();}
