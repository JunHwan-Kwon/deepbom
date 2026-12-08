#!/usr/bin/env python3
"""Install the exact upstream GGUF decoder used by full-payload receipts."""
import argparse,hashlib,json,pathlib,urllib.request
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('.local-validation/full-payload-sources'));a=p.parse_args()
source=json.loads(pathlib.Path('config/payload-decoder-sources.json').read_text());a.output.mkdir(parents=True,exist_ok=True)
for row in source['files']:
 target=a.output/row['local_path'];target.parent.mkdir(parents=True,exist_ok=True)
 raw=target.read_bytes() if target.exists() else urllib.request.urlopen(row['url'],timeout=60).read()
 if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Pinned source hash mismatch: '+row['local_path'])
 target.write_bytes(raw)
(a.output/'gguf/__init__.py').write_text('')
# Runtime source list contains only Python members; the license is retained alongside them.
(a.output/'sources.json').write_text(json.dumps({'commit':source['commit'],'files':[{k:v for k,v in r.items()if k!='local_path'}for r in source['files']if r['path'].endswith('.py')]},indent=2)+'\n')
print('Verified pinned GGUF decoder sources and license:',a.output)
