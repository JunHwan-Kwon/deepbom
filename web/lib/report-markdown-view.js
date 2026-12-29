// Text-only Markdown presentation: artifact strings can never introduce HTML.
const element=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
function inline(node,text){
 for(const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g))node.append(part.startsWith('**')?element('strong',part.slice(2,-2)):part.startsWith('`')?element('code',part.slice(1,-1)):document.createTextNode(part));
}
function body(lines){
 const fragment=document.createDocumentFragment();let table,list,code;
 for(const line of lines){
  if(line.startsWith('```')){if(code)code=null;else{code=element('pre');fragment.append(code);}continue;}
  if(code){code.append(document.createTextNode(line+'\n'));continue;}
  if(!line.trim()){table=list=null;continue;}
  if(/^\|[\s:|\-]+\|$/.test(line))continue;
  if(line.startsWith('|')){if(!table){table=element('table');fragment.append(table);}const row=element('tr');for(const cell of line.slice(1).replace(/\|\s*$/,'').split(/(?<!\\)\|/)){const n=element(table.rows.length?'td':'th');inline(n,cell.trim().replaceAll('\\|','|'));row.append(n);}table.append(row);continue;}
  table=null;const heading=/^(#{1,6})\s+(.+)$/.exec(line),bullet=/^[-*]\s+(.+)$/.exec(line);
  if(bullet){if(!list){list=element('ul');fragment.append(list);}const li=element('li');inline(li,bullet[1]);list.append(li);continue;}
  list=null;const n=element(heading?'h'+Math.min(6,heading[1].length+1):'p');inline(n,heading?heading[2]:line);fragment.append(n);
 }
 return fragment;
}
export function renderReportMarkdown(root,markdown){
 const fragment=document.createDocumentFragment(),sections=String(markdown).split(/\n(?=## )/);
 fragment.append(body(sections.shift().split('\n')));
 for(const section of sections){const [title,...lines]=section.split('\n'),details=element('details');details.append(element('summary',title.replace(/^##\s+/,'')));details.addEventListener('toggle',()=>{if(details.open&&!details.dataset.loaded){details.append(body(lines));details.dataset.loaded='true';}});fragment.append(details);}
 root.replaceChildren(fragment);
}
