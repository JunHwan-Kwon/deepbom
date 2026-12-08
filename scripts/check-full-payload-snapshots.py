#!/usr/bin/env python3
"""Offline verification of published payload receipt conservation and hashes."""
import gzip,hashlib,json,pathlib
count=0
for root in pathlib.Path('evidence/models/payload-checks').glob('*'):
 if not root.is_dir():continue
 c=json.loads((root/'catalog.json').read_text());files=total=0
 for m in c['models']:
  verified=0
  for f in m['files']:
   p=root/f['file'];assert p.resolve().is_relative_to(root.resolve());compressed=p.read_bytes();raw=gzip.decompress(compressed)
   assert hashlib.sha256(compressed).hexdigest()==f['sha256'] and hashlib.sha256(raw).hexdigest()==f['decoded_sha256']
   r=json.loads(raw);assert r['repository']==m['repository'] and r['revision']==m['revision'] and r['path']==f['path']
   assert r['verified_file_sha256']==f['verified_file_sha256'] and r['bytes_read']==r['size_bytes']==f['verified_bytes']
   assert r['tensor_count']==len(r['tensors'])==f['tensor_count'];assert r['producer_sha256']==c['producer_sha256']
   for t in r['tensors']:
    assert len(t['payload_sha256'])==64
    s=t.get('numerical_statistics')
    if s:
     assert s['value_count']==t['elements']
     assert s['value_count']==s['finite_value_count']+s['nan_value_count']+s['positive_infinity_value_count']+s['negative_infinity_value_count']
   files+=1;total+=r['size_bytes'];verified+=r['size_bytes']
  assert m['verified_bytes']==verified and m['completed_files']==len(m['files'])
  if m['status']=='complete':assert m['planned_files']>0 and m['completed_files']==m['planned_files'] and m['verified_bytes']==m['planned_bytes']
 assert files==c['completed_files'] and total==c['verified_bytes'];count+=files
 for f in c.get('supplemental',[]):
  raw=(root/f['file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==f['sha256'];json.loads(gzip.decompress(raw))
 validation=root/'validation-cyclonedx-cli.json'
 if validation.exists():
  receipt=json.loads(validation.read_text());bom_catalog=json.loads((root/'boms/catalog.json').read_text())
  expected={m['downloads'][kind]['cyclonedx-1.7']['path'] for m in bom_catalog['models'] for kind in ['standard','extended']}
  assert {r['path']for r in receipt['rows']}==expected and receipt['documents']==len(expected)
  for row in receipt['rows']:
   assert row['status']=='passed'and row['validator_exit_code']==0
   assert hashlib.sha256(pathlib.Path(row['path']).read_bytes()).hexdigest()==row['sha256']
print('Published full-payload snapshots verified:' ,count,'file receipts; incomplete models are never marked complete.')
