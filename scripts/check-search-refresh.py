#!/usr/bin/env python3
"""Check persisted queue identities; no network and no model execution."""
import base64,gzip,hashlib,json,pathlib,re,subprocess
root=pathlib.Path('evidence/search/incremental');state=json.loads(pathlib.Path('evidence/search/refresh-state.json').read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
assert state['schema']=='deepbom.search_refresh_state.v1'
for key,job in state['jobs'].items():
    assert re.fullmatch('[a-f0-9]{64}',key)
    assert job['status'] in {'pending','complete','retry_pending','review_required'} and 0<=job['attempts']<=3
    d=job['descriptor'];assert d['access']=='anonymous_public' and re.fullmatch('[a-f0-9]{40,64}',d['revision']) and re.fullmatch('[a-f0-9]{64}',d['artifact_sha256'])
    if job['status']=='complete':
        record=job['result']['record'];assert re.fullmatch(r'records/[\w.-]+\.json',record)
        row=json.loads((root/record).read_text());assert row['artifact_sha256']==d['artifact_sha256'] and row['revision']==d['revision']
for file in (root/'records').glob('*.json'):
    row=json.loads(file.read_text());p=row['profile'];assert re.fullmatch(r'profiles/[\w.-]+\.json\.gz',p['file'])
    compressed=(root/p['file']).read_bytes();assert len(compressed)==p['bytes'] and sha(compressed)==p['sha256']
    decoded=gzip.decompress(compressed);assert len(decoded)==p['decoded_bytes'] and sha(decoded)==p['decoded_sha256']
    doc=json.loads(decoded);assert doc['identity'].get('artifact_sha256')==row.get('artifact_sha256') and doc['identity']['revision']==row['revision']
    if row.get('evidence',{}).get('observation_path','').startswith(str(root/'headers')):
        observation=pathlib.Path(row['evidence']['observation_path']);compressed=observation.read_bytes();assert sha(compressed)==observation.name.split('.')[0]
        observed=json.loads(gzip.decompress(compressed));assert observed['revision']==row['revision'] and observed['repository']==row['repository']
        assert doc['scope']['payload_status']=='not_scanned' and doc['scope']['model_execution'] is False
        assert not row.get('artifact_sha256') and all(not t.get('payload_sha256') for t in doc['tensors'])
        request=[];names=set()
        for artifact in observed['artifacts']:
            header=base64.b64decode(artifact['header_base64']);assert sha(header)==artifact['header_sha256']
            request.append({'header_hex':header.hex(),'file_size':artifact['size_bytes']})
            names.update((artifact['path'],name) for name in json.loads(header[8:]) if name!='__metadata__')
        assert names=={(t['file'],t['name']) for t in doc['tensors']}
        subprocess.run(['python3','scripts/major-model-evidence-oracle.py'],input=json.dumps(request),text=True,stdout=subprocess.DEVNULL,check=True)
for file in (root/'observations').glob('*.json'):assert sha(file.read_bytes())==file.stem
for file in (root/'runs').glob('*.json'):assert sha(file.read_bytes())==file.stem
print(json.dumps({'status':'passed','queue_jobs':len(state['jobs']),'retained_records':len(list((root/'records').glob('*.json')))}))
