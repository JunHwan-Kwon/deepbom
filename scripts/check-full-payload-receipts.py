#!/usr/bin/env python3
"""Cross-check full NumPy receipts against the earlier independent JS decoder."""
import gzip,hashlib,json,math,pathlib,argparse
p=argparse.ArgumentParser();p.add_argument('--results',type=pathlib.Path,default=pathlib.Path('.local-validation/full-payload-20261208/results'));a=p.parse_args()
e=json.loads(gzip.decompress(pathlib.Path('evidence/models/runs/2026-12-08-meta-access/evidence.json.gz').read_bytes()));count=tensors=0;rows=[]
for m in e['rows']:
 slug=m['repository'].replace('/','--')+'-'+hashlib.sha256(m['repository'].encode()).hexdigest()[:8]
 for i,f in enumerate(m['files']):
  if not f.get('verified_file_sha256'):continue
  key=hashlib.sha256(json.dumps([m['repository'],m['revision'],f['path']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest();path=a.results/'files'/f'{key}.json.gz'
  if not path.exists():continue
  new=json.loads(gzip.decompress(path.read_bytes()));old=json.loads(gzip.decompress((pathlib.Path('.local-validation/model-bom-extended-20261208/full')/slug/f'artifact-{i:04}.json.gz').read_bytes()))['payload_analysis']['tensor_numerical_integrity']['tensor_records']
  assert new['verified_file_sha256']==f['verified_file_sha256'];byname={t['name']:t for t in new['tensors']}
  for o in old:
   n=byname[o['tensor_name']];stats=n['numerical_statistics'];assert n['payload_sha256']==o['payload_sha256']
   for k in ['value_count','finite_value_count','nan_value_count','positive_infinity_value_count','negative_infinity_value_count','zero_value_count','negative_zero_value_count','negative_value_count']:
    assert stats[k]==o[k],(m['repository'],o['tensor_name'],k,stats[k],o[k])
   for k in ['minimum_finite','maximum_finite']:
    expected=o.get(k+'_decimal',o.get(k));actual=stats[k]
    assert str(actual)==str(expected) or float(actual)==float(expected),(m['repository'],o['tensor_name'],k,actual,expected)
   for k in ['arithmetic_mean_finite','l2_norm_finite','rms_finite']:
    if o.get(k)is not None:assert math.isclose(stats[k],o[k],rel_tol=1e-11,abs_tol=1e-12),(m['repository'],o['tensor_name'],k,stats[k],o[k])
   tensors+=1
  count+=1;rows.append({'repository':m['repository'],'path':f['path'],'verified_file_sha256':f['verified_file_sha256'],'tensors':len(old),'status':'passed'})
result={'schema':'deepbom.full_payload_decoder_crosscheck.v1','files':count,'tensors':tensors,'rows':rows,'checks':'Every tensor payload SHA-256; exact decoded counts and extrema; mean/L2/RMS against the independent JavaScript exact-moments implementation (relative tolerance 1e-11, absolute 1e-12). Earlier unavailable moments stay unassessed.'}
(a.results/'decoder-crosscheck.json').write_text(json.dumps(result,indent=2)+'\n');print('Independent full-payload JS/NumPy cross-check:',count,'files',tensors,'tensors')
