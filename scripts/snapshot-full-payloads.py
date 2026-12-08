#!/usr/bin/env python3
"""Publish an immutable checkpoint of completed full-payload receipts, never in-flight files."""
import argparse,collections,gzip,hashlib,json,pathlib,shutil,datetime
p=argparse.ArgumentParser();p.add_argument('--results',type=pathlib.Path,default=pathlib.Path('.local-validation/full-payload-20261208/results'));p.add_argument('--plan',type=pathlib.Path,default=pathlib.Path('.local-validation/full-payload-20261208/plan.json'));p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
if a.output.exists():raise ValueError('Snapshot destination already exists; create a new checkpoint')
plan=json.loads(a.plan.read_text());summary=json.loads((a.results/'summary.json').read_text());a.output.mkdir(parents=True);(a.output/'files').mkdir()
rows=[];verified=0;count=0
for m in plan['models']:
 files=[]
 for f in m['files']:
  key=hashlib.sha256(json.dumps([m['repository'],m['revision'],f['path']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest();p=a.results/'files'/f'{key}.json.gz'
  if not p.exists():continue
  compressed=p.read_bytes();raw=gzip.decompress(compressed);r=json.loads(raw)
  assert r['repository']==m['repository'] and r['revision']==m['revision'] and r['path']==f['path']
  assert r['verified_file_sha256']==f['upstream_sha256'] and r['bytes_read']==r['size_bytes']==f['size_bytes']
  assert r['tensor_count']==len(r['tensors']) and r['producer_sha256']==summary['producer_sha256']
  assert r['status']in ['complete','complete_with_unassessed_values']
  target=a.output/'files'/p.name;target.write_bytes(compressed);verified+=r['size_bytes'];count+=1
  files.append({'path':f['path'],'file':'files/'+p.name,'sha256':hashlib.sha256(compressed).hexdigest(),'decoded_sha256':hashlib.sha256(raw).hexdigest(),
   'compressed_bytes':len(compressed),'verified_file_sha256':r['verified_file_sha256'],'verified_bytes':r['size_bytes'],'tensor_count':r['tensor_count'],'status':r['status'],
   'nonfinite_value_count':sum((t.get('numerical_statistics')or {}).get('nonfinite_value_count',0)for t in r['tensors']),
   'invalid_encoding_value_count':sum((t.get('numerical_statistics')or {}).get('invalid_encoding_value_count',0)for t in r['tensors'])})
 expected=sum(f['size_bytes']for f in m['files']);done=sum(f['verified_bytes']for f in files)
 rows.append({'repository':m['repository'],'revision':m['revision'],'planned_files':len(m['files']),'completed_files':len(files),'planned_bytes':expected,'verified_bytes':done,
  'status':'complete'if files and len(files)==len(m['files']) and all(f['status']=='complete'for f in files)else 'no_selected_weight_format'if not m['files']else 'incomplete',
  'files':files})
catalog={'schema':'deepbom.full_payload_catalog.v1','captured_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_snapshot':plan['source_snapshot'],
 'producer_sha256':summary['producer_sha256'],'planned_files':sum(len(m['files'])for m in plan['models']),'completed_files':count,'verified_bytes':verified,
 'model_status_counts':dict(collections.Counter(m['status']for m in rows)),'models':rows,
 'boundary':'Every completed file was read in full and SHA-256 matched the pinned upstream identity. Supported stored scalar/block values were scanned without sampling. Packed SafeTensors integers remain stored codes unless an explicit reconstruction receipt exists. Completion does not assert accuracy, absence of all anomalies, training provenance or safety.'}
(a.output/'catalog.json').write_text(json.dumps(catalog,indent=2)+'\n');shutil.copyfile(a.results/'producer.json',a.output/'producer.json')
if (a.results/'decoder-crosscheck.json').exists():shutil.copyfile(a.results/'decoder-crosscheck.json',a.output/'decoder-crosscheck.json')
print('Published checkpoint',count,'files',verified,'bytes',catalog['model_status_counts'])
