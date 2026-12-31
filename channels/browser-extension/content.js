// Packaged DOM-only enhancement: no model bytes, credentials or background fetch.
(()=>{let current='',timer;
 const validRepo=value=>typeof value==='string'&&/^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(value)&&!['spaces','datasets','api','docs'].includes(value.split('/')[0]);
 const link=(label,url)=>{const a=document.createElement('a');a.textContent=label;a.href=url;a.target='_blank';a.rel='noopener noreferrer';a.style.marginRight='1rem';return a;};
 function bases(){
  const result=new Set();let budget=2000;
  function add(value){for(const item of Array.isArray(value)?value:[value]){const name=typeof item==='string'?item:item?.name;if(validRepo(name))result.add(name);}}
  function walk(value,depth=0){if(!value||typeof value!=='object'||depth>8||--budget<0)return;for(const [key,v]of Object.entries(value)){if(key==='base_model')add(v);else if(typeof v==='object')walk(v,depth+1);}}
  for(const node of document.querySelectorAll('[data-props],script[type="application/json"]')){const raw=node.getAttribute('data-props')||node.textContent;if(raw.length>512*1024)continue;try{walk(JSON.parse(raw));}catch{}if(budget<0)break;}
  for(const meta of document.querySelectorAll('meta[name="base_model"],meta[property="base_model"]'))add(meta.content);
  return [...result].slice(0,8);
 }
 function render(){
  const parts=location.pathname.split('/').filter(Boolean),repo=parts.slice(0,2).join('/');
  if(current!==location.pathname){document.getElementById('deepbom-actions')?.remove();document.querySelectorAll('.deepbom-file-link').forEach(e=>e.remove());document.querySelectorAll('[data-deepbom-linked]').forEach(e=>delete e.dataset.deepbomLinked);current=location.pathname;}
  if(!validRepo(repo)||['settings','organizations','collections'].includes(parts[0]))return;
  const heading=document.querySelector('h1');if(!heading)return;
  let box=document.getElementById('deepbom-actions');
  if(!box){box=document.createElement('p');box.id='deepbom-actions';box.append(link('Inspect with DEEPBOM','https://deepbom.org/request/?hf='+encodeURIComponent('https://huggingface.co/'+repo)),link('Recorded evidence','https://deepbom.org/request/?hf='+encodeURIComponent(repo)));heading.after(box);}
  for(const base of bases().filter(b=>b!==repo))if(![...box.querySelectorAll('[data-base-model]')].some(a=>a.dataset.baseModel===base)){const a=link('Compare with base model: '+base,'https://deepbom.org/diff/?'+new URLSearchParams({a:'https://huggingface.co/'+base,b:'https://huggingface.co/'+repo}));a.dataset.baseModel=base;a.title='Publisher-declared base model. Choose exact files on DEEPBOM; this is not verified ancestry.';box.append(a);}
  for(const a of document.querySelectorAll('a[href*="/blob/"],a[href*="/resolve/"],a[href*="/tree/"]')){
   let url;try{url=new URL(a.href);}catch{continue;}
   if(url.origin!=='https://huggingface.co'||a.dataset.deepbomLinked||! /\.(onnx|tflite|safetensors|gguf|mlmodel|mlpackage|pte|ptd)\/?$/i.test(url.pathname))continue;
   const params=new URLSearchParams();
   if(/\.mlpackage\/?$/i.test(url.pathname)){const p=url.pathname.split('/').filter(Boolean);params.set('hf','https://huggingface.co/'+p.slice(0,2).join('/')+'/tree/'+p[3]);params.set('package',decodeURIComponent(p.slice(4).join('/')));}
   else params.set('hf',url.href);
   a.dataset.deepbomLinked='true';const inspect=link(' · Inspect','https://deepbom.org/request/?'+params);inspect.className='deepbom-file-link';a.after(inspect);
  }
 }
 const observer=new MutationObserver(()=>{clearTimeout(timer);timer=setTimeout(render,200);});observer.observe(document.body,{childList:true,subtree:true,attributes:true,attributeFilter:['data-props']});addEventListener('popstate',render);render();
})();
