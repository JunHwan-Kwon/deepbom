export function mountSiteNavigation(){
 const nav=document.querySelector('header nav[aria-label="Main navigation"]');
 if(!nav||nav.dataset.collapsible)return;
 const button=document.createElement('button');button.type='button';button.className='site-menu-toggle';button.textContent='Menu';
 nav.id||='siteNavigation';button.setAttribute('aria-controls',nav.id);button.setAttribute('aria-expanded','false');
 const theme=nav.querySelector('#themeToggle');if(theme)nav.after(theme);
 nav.before(button);nav.dataset.collapsible='true';
 const set=open=>{button.setAttribute('aria-expanded',String(open));nav.dataset.open=String(open);};
 button.addEventListener('click',()=>set(button.getAttribute('aria-expanded')!=='true'));
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&button.getAttribute('aria-expanded')==='true'){set(false);button.focus();}});
 document.addEventListener('click',e=>{if(!nav.contains(e.target)&&!button.contains(e.target))set(false);});
 nav.addEventListener('click',e=>{if(e.target.closest('a'))set(false);});
}
