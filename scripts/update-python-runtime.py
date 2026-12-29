"""Review and pin all platform wheels for an explicitly selected Node runtime."""
import argparse, concurrent.futures, hashlib, io, json, pathlib, urllib.request, zipfile
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('version')
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
lock_path = root / 'config/python-runtime.v1.json'
lock = json.loads(lock_path.read_text())
url = f'https://pypi.org/pypi/{lock["distribution"]}/{a.version}/json'
with urllib.request.urlopen(url, timeout=60) as r:
    release = json.load(r)

def inspect(old):
    suffix = old['filename'].split('-none-', 1)[1]
    matches = [f for f in release['urls'] if f['filename'].endswith('-none-' + suffix) and not f['yanked']]
    if len(matches) != 1:
        raise ValueError(f'Expected one supported wheel for {suffix}')
    f = matches[0]
    with urllib.request.urlopen(f['url'], timeout=180) as r:
        data = r.read(f['size'] + 1)
    if len(data) != f['size'] or hashlib.sha256(data).hexdigest() != f['digests']['sha256']:
        raise ValueError('Registry wheel digest mismatch: ' + f['filename'])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        binary = z.read(old['executable']['path'])
    return {**old, 'filename': f['filename'], 'url': f['url'], 'size': len(data),
            'sha256': f['digests']['sha256'], 'executable': {**old['executable'],
            'byte_length': len(binary), 'sha256': hashlib.sha256(binary).hexdigest()}}

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    wheels = list(pool.map(inspect, lock['wheels']))
lock.update(version=a.version, node_version=a.version, registry=url, wheels=wheels)
lock_path.write_text(json.dumps(lock, indent=2) + '\n')
project = root / 'channels/python/pyproject.toml'
s = project.read_text()
import re
s, n = re.subn(r'nodejs-wheel-binaries==[0-9.]+', 'nodejs-wheel-binaries==' + a.version, s)
if n != 1:
    raise ValueError('Expected exactly one Python runtime dependency')
project.write_text(s)
print(f'Pinned {len(wheels)} registry-verified wheels for Node {a.version}; run the platform matrix before publishing.')
