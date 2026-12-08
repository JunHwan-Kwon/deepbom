#!/usr/bin/env python3
"""Extract lossless DEEPBOM Extended evidence using only Python's standard library."""
import argparse, base64, gzip, hashlib, io, json, pathlib, re

def extract(document, output, max_bytes):
    if document.get('bomFormat') == 'CycloneDX':
        candidates = [p['value'] for p in document.get('properties', []) if p.get('name') == 'deepbom:extendedEvidence']
    elif document.get('spdxVersion') == 'SPDX-2.3':
        candidates = [a.get('comment', '') for a in document.get('annotations', [])]
    else:
        candidates = [n.get('statement', '') for n in document.get('@graph', []) if n.get('type') == 'Annotation']
    payloads = []
    for value in candidates:
        try: payload = json.loads(value)
        except (ValueError, TypeError): continue
        if isinstance(payload, dict) and payload.get('schema') == 'deepbom.bom_extended_evidence.v1': payloads.append(payload)
    if len(payloads) != 1: raise ValueError('Expected exactly one Extended evidence record')
    output.mkdir(parents=True, exist_ok=True)
    names = set()
    for block in payloads[0]['blocks']:
        name = block['name']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,120}', name) or name in names: raise ValueError('Invalid or duplicate block name')
        names.add(name)
        if block['encoding'] != 'gzip+base64' or block['media_type'] != 'application/json': raise ValueError('Unsupported encoding')
        size = block['byte_length']
        if not isinstance(size, int) or size < 0 or size > max_bytes: raise ValueError('Block exceeds extraction limit')
        compressed = base64.b64decode(block['content'], validate=True)
        if hashlib.sha256(compressed).hexdigest() != block['compressed_sha256']: raise ValueError('Compressed hash mismatch')
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream: data = stream.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != block['sha256']: raise ValueError('Decoded size/hash mismatch')
        json.loads(data)
        target = output / (name + '.json')
        # Never overwrite existing files or follow a pre-existing symlink.
        with target.open('xb') as stream: stream.write(data)
    return len(names)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bom', type=pathlib.Path)
    parser.add_argument('--output', type=pathlib.Path, required=True)
    parser.add_argument('--max-block-mib', type=int, default=512)
    args = parser.parse_args()
    with args.bom.open(encoding='utf-8') as stream: document = json.load(stream)
    print(f'Extracted {extract(document, args.output, args.max_block_mib * 1024**2)} verified JSON blocks')
