export function createSearchWorkerClient({onStatus=()=>{},onFailure=()=>{}}={}) {
  const worker=new Worker('/search/search-worker.js',{type:'module',name:'deepbom-model-search'});
  const pending=new Map();let sequence=0,closed=false;
  function close(message='Search was restarted.'){
    closed=true;worker.terminate();
    for(const p of pending.values()){clearTimeout(p.timer);p.reject(Error(message));}pending.clear();
  }
  function fail(message){close(message);onFailure(message);}
  worker.onmessage=({data})=>{
    const p=pending.get(data.id);if(!p)return;
    if(data.type==='status'){onStatus(data.message);return;}
    clearTimeout(p.timer);pending.delete(data.id);
    data.type==='error'?p.reject(Error(data.message)):p.resolve(data.result);
  };
  worker.onerror=e=>fail(e.message||'Search worker failed.');
  worker.onmessageerror=()=>fail('Search returned an unreadable result.');
  return {close,request(operation,payload={}){return new Promise((resolve,reject)=>{
    if(closed){reject(Error('Search is unavailable. Retry loading.'));return;}
    const id=++sequence,timer=setTimeout(()=>fail('Search timed out. Retry loading.'),180000);
    pending.set(id,{resolve,reject,timer});
    try{worker.postMessage({id,operation,payload});}catch(error){clearTimeout(timer);pending.delete(id);reject(error);}
  });}};
}
