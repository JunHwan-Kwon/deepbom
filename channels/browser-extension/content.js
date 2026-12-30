// No remote code, background requests, model uploads, history or credential access.
(()=>{let current='',observer;
 function render(){const parts=location.pathname.split('/').filter(Boolean);if(parts.length<2||['spaces','datasets','docs','settings','organizations','collections','api'].includes(parts[0]))return;const repo=parts.slice(0,2).join('/');if(!/^[\w.-]+\/[\w.-]+$/.test(repo))return;
 const heading=document.querySelector('h1');if(!heading)return;
 if(!document.getElementById('deepbom-actions')){const box=document.createElement('p');box.id='deepbom-actions';for(const [label,url]of [['Inspect with DEEPBOM','https://deepbom.org/request/?hf='+encodeURIComponent('https://huggingface.co/'+repo)],['Recorded evidence','https://deepbom.org/request/?hf='+encodeURIComponent(repo)]]){const a=document.createElement('a');a.textContent=label;a.href=url;a.target='_blank';a.rel='noopener noreferrer';a.style.marginRight='1rem';box.append(a);}heading.after(box);}
 for(const a of document.querySelectorAll('a[href*="/blob/"]')){if(new URL(a.href).origin!=='https://huggingface.co'||a.dataset.deepbomLinked||! /\.(onnx|tflite|safetensors|gguf|mlmodel|pte)$/i.test(new URL(a.href).pathname))continue;a.dataset.deepbomLinked='true';const inspect=document.createElement('a');inspect.className='deepbom-file-link';inspect.textContent=' · Inspect';inspect.href='https://deepbom.org/request/?hf='+encodeURIComponent(a.href);inspect.target='_blank';inspect.rel='noopener noreferrer';a.after(inspect);}
 current=location.pathname;
 }
 let timer;observer=new MutationObserver(()=>{clearTimeout(timer);timer=setTimeout(()=>{if(current!==location.pathname){document.getElementById('deepbom-actions')?.remove();document.querySelectorAll('.deepbom-file-link').forEach(e=>e.remove());document.querySelectorAll('[data-deepbom-linked]').forEach(e=>delete e.dataset.deepbomLinked);}render();},250);});observer.observe(document.body,{childList:true,subtree:true});render();
})();
