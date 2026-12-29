"""Regenerate the checked-in Latin/Greek UI font using fonttools 4.63.0 + Brotli.
Usage: python scripts/subset-interface-fonts.py /path/to/pinned/InterVariable.woff2
The original source URL and digest are retained in web/fonts/sources.json.
"""
import hashlib, json, sys
from pathlib import Path
from fontTools import subset

manifest = Path('web/fonts/sources.json')
rows = json.loads(manifest.read_text())
record = rows[0]
source = Path(sys.argv[1])
expected = record.get('upstream_sha256', record['sha256'])
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, 'Upstream font identity differs'
ranges = 'U+0000-024F,U+0370-03FF,U+2000-206F,U+20AC,U+2100-214F,U+2190-21FF,U+2200-22FF'
output = Path('web/fonts/inter.woff2')
subset.main([str(source), '--output-file='+str(output), '--flavor=woff2', '--unicodes='+ranges, '--layout-features=*'])
record.update(upstream_sha256=expected, sha256=hashlib.sha256(output.read_bytes()).hexdigest(), bytes=output.stat().st_size, subset_unicode=ranges, generator='fonttools 4.63.0')
manifest.write_text(json.dumps(rows, indent=2)+'\n')
