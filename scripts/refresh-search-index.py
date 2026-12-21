#!/usr/bin/env python3
"""Bounded anonymous discovery -> immutable evidence -> retryable local queue.
No remote code, authentication, model execution, or raw-weight publication.
"""
import argparse, datetime, hashlib, json, os, pathlib, re, subprocess, tempfile, urllib.request, urllib.parse

def digest(b): return hashlib.sha256(b).hexdigest()
def encode(o): return (json.dumps(o, sort_keys=True, separators=(',', ':'))+'\n').encode()
def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb') as f: f.write(data)
    except FileExistsError:
        if path.read_bytes()!=data: raise ValueError('Immutable snapshot collision: '+str(path))
def fetch(url, maximum, timeout=60):
    req=urllib.request.Request(url, headers={'User-Agent':'DEEPBOM-Public-Search/2', 'Accept':'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data=response.read(maximum+1)
        if len(data)>maximum: raise ValueError('Response exceeds byte budget')
        return data

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',default='config/model-search-refresh.v1.json');p.add_argument('--state',default='evidence/search/refresh-state.json');p.add_argument('--output',default='evidence/search/incremental');p.add_argument('--process',action='store_true');p.add_argument('--offline',action='store_true');a=p.parse_args()
    policy=json.loads(pathlib.Path(a.policy).read_text());statepath=pathlib.Path(a.state);out=pathlib.Path(a.output)
    state=json.loads(statepath.read_text()) if statepath.exists() else {'schema':'deepbom.search_refresh_state.v1','jobs':{},'discoveries':[]}
    now=datetime.datetime.now(datetime.timezone.utc).isoformat(); events=[]
    for repo in [] if a.offline else policy['repositories']:
        if not re.fullmatch(r'[\w.-]+/[\w.-]+',repo): raise ValueError('Unsafe repository name')
        try:
            raw=fetch('https://huggingface.co/api/models/'+repo+'?blobs=true',4*1024*1024);doc=json.loads(raw)
            source_hash=digest(raw);immutable(out/'observations'/(source_hash+'.json'),raw)
            if doc.get('private') is not False or doc.get('gated') is not False: raise ValueError('Not anonymously public and ungated')
            license=doc.get('cardData',{}).get('license');revision=doc.get('sha')
            if license not in policy['licenses'] or not re.fullmatch(r'[a-f0-9]{40,64}',revision or ''): raise ValueError('License/revision requires review')
            for item in doc.get('siblings',[]):
                name=item['rfilename'];fmt=name.rsplit('.',1)[-1];size=item.get('size');sha=item.get('lfs',{}).get('sha256')
                if fmt not in policy['formats']: continue
                if not size or size>policy['max_artifact_bytes'] or not re.fullmatch(r'[a-f0-9]{64}',sha or ''): events.append({'repository':repo,'file':name,'status':'not_scheduled','reason':'missing_full_identity_or_size_budget'});continue
                if any(x in ('','..','.') for x in name.split('/')):raise ValueError('Unsafe artifact path')
                key=digest(encode([repo,revision,name,sha,policy['assessment_revision']]))
                if key in state['jobs']: continue
                parents=doc.get('cardData',{}).get('base_model',[]);parents=[parents] if isinstance(parents,str) else parents
                state['jobs'][key]={'status':'pending','attempts':0,'size':size,'descriptor':{'repository':repo,'revision':revision,'path':name,'artifact_sha256':sha,'license':license,'format':fmt,'access':'anonymous_public','observed_at':now,'assessment_revision':policy['assessment_revision'],'source_sha256':source_hash,'source_url':f'https://huggingface.co/{repo}/blob/{revision}/{urllib.parse.quote(name)}','license_url':f'https://huggingface.co/{repo}/blob/{revision}/README.md','task':doc.get('pipeline_tag'),'size_bytes':size,'base_models':parents if isinstance(parents,list) else [],'base_model_relation':doc.get('cardData',{}).get('base_model_relation','base_model')}}
            events.append({'repository':repo,'revision':revision,'source_sha256':source_hash,'status':'observed'})
        except Exception as exc: events.append({'repository':repo,'status':'discovery_failed','reason':str(exc)[:400]})
    def checkpoint():
        statepath.parent.mkdir(parents=True,exist_ok=True)
        temporary=statepath.with_suffix('.tmp');temporary.write_bytes(encode(state));os.replace(temporary,statepath)
    checkpoint()
    budget=policy['max_run_bytes'];processed=0
    if a.process:
        for key,job in state['jobs'].items():
            if job['status']=='complete' or job['attempts']>=policy['max_attempts'] or processed>=policy['max_jobs'] or job['size']>budget:continue
            d=job['descriptor'];job['attempts']+=1;processed+=1;budget-=job['size']
            try:
                url=f"https://huggingface.co/{d['repository']}/resolve/{d['revision']}/{urllib.parse.quote(d['path'])}"
                raw=fetch(url,job['size'],policy['artifact_timeout_seconds'])
                if len(raw)!=job['size'] or digest(raw)!=d['artifact_sha256']:raise ValueError('Downloaded artifact identity mismatch')
                with tempfile.TemporaryDirectory(prefix='deepbom-search-') as temp:
                    tmp=pathlib.Path(temp);model=tmp/('model.'+d['format']);model.write_bytes(raw);del raw
                    desc=tmp/'descriptor.json';desc.write_bytes(encode(d))
                    result=subprocess.run(['node','scripts/inspect-search-artifact.mjs',str(model),str(desc),str(out)],check=True,capture_output=True,text=True,timeout=policy['artifact_timeout_seconds'])
                    job['result']=json.loads(result.stdout.strip().splitlines()[-1]);job['status']='complete';job.pop('error',None)
            except Exception as exc:job['status']='retry_pending' if job['attempts']<policy['max_attempts'] else 'review_required';job['error']=str(exc)[:400]
            events.append({'job':key,'status':job['status'],'attempt':job['attempts']})
            checkpoint()
    event={'schema':'deepbom.search_refresh_event.v1','observed_at':now,'policy_sha256':digest(pathlib.Path(a.policy).read_bytes()),'events':events}
    payload=encode(event);immutable(out/'runs'/(digest(payload)+'.json'),payload)
    statepath.parent.mkdir(parents=True,exist_ok=True);temp=statepath.with_suffix('.tmp');temp.write_bytes(encode(state));os.replace(temp,statepath)
    print(json.dumps({'jobs':len(state['jobs']),'completed':sum(j['status']=='complete' for j in state['jobs'].values()),'processed':processed,'discovery_failures':sum(e['status']=='discovery_failed' for e in events),'event_sha256':digest(payload)}))
if __name__=='__main__':main()
