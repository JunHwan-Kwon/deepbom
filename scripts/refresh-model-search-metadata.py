#!/usr/bin/env python3
"""Record anonymous Hub observations; never read a token or fetch model weights."""
import argparse, concurrent.futures, datetime, gzip, hashlib, json, pathlib, urllib.error, urllib.request

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--manifest', default='corpus/major-model-evidence-2026-12-08.manifest.json')
args = p.parse_args()
target = pathlib.Path(args.output)
if target.exists():
    raise SystemExit('Snapshot already exists; choose a new output to retain prior observations.')
models = json.loads(pathlib.Path(args.manifest).read_text())['models']

def observe(model):
    repository, revision = model['repository'], model['revision']
    url = f'https://huggingface.co/api/models/{repository}/revision/{revision}'
    row = {'repository': repository, 'revision': revision, 'url': url,
           'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'DEEPBOM-public-model-search/1.0', 'Accept': 'application/json'})
        with urllib.request.urlopen(request, timeout=45) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError('Metadata exceeds 8 MiB')
        document = json.loads(raw)
        if document.get('sha') != revision:
            raise ValueError('Revision mismatch')
        row.update(status='observed', response_sha256=hashlib.sha256(raw).hexdigest(),
                   raw_response=raw.decode('utf-8'), response=document)
    except (OSError, ValueError, urllib.error.HTTPError) as error:
        row.update(status='unavailable', error_code=getattr(error, 'code', type(error).__name__))
    return row

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    rows = list(pool.map(observe, models))
document = {'schema': 'deepbom.public_search_hub_observations.v1',
            'authentication': 'none', 'models': rows,
            'boundary': 'Publisher declarations and Hub counters are source observations, not verified ancestry or unique users.'}
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(gzip.compress(json.dumps(document, separators=(',', ':')).encode(), mtime=0))
print(json.dumps({'file': str(target), 'observed': sum(r['status'] == 'observed' for r in rows),
                  'unavailable': [r['repository'] for r in rows if r['status'] != 'observed']}))
