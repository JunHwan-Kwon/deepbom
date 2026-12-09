#!/usr/bin/env python3
"""Check persisted queue identities; no network and no model execution."""
import gzip,hashlib,json,pathlib,re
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
    doc=json.loads(decoded);assert doc['identity']['artifact_sha256']==row['artifact_sha256'] and doc['identity']['revision']==row['revision']
for file in (root/'observations').glob('*.json'):assert sha(file.read_bytes())==file.stem
for file in (root/'runs').glob('*.json'):assert sha(file.read_bytes())==file.stem
print(json.dumps({'status':'passed','queue_jobs':len(state['jobs']),'retained_records':len(list((root/'records').glob('*.json')))}))
