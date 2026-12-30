#!/usr/bin/env python3
"""Create copies for a local integrity acceptance test. Never modify the input."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def generate(source, destination, offset):
    source = Path(source)
    if source.is_symlink() or not source.is_file():
        raise ValueError('Choose a regular file, not a symbolic link.')
    size = source.stat().st_size
    if not 0 < size <= 64 * 1024 * 1024 or not 0 <= offset < size:
        raise ValueError('Use a nonempty file up to 64 MiB and an in-range byte offset.')
    destination = Path(destination)
    # A new directory is mandatory; no overwrite of inputs or previous evidence.
    destination.mkdir(parents=False, exist_ok=False)
    suffix = source.suffix
    names = ['unchanged' + suffix, 'one-bit-change' + suffix, 'truncated' + suffix]
    shutil.copyfile(source, destination / names[0])
    if (destination / names[0]).stat().st_size != size:
        raise ValueError('Source changed during fixture creation; discard this output.')
    for name in names[1:]:
        shutil.copyfile(destination / names[0], destination / name)
    with (destination / names[1]).open('r+b') as stream:
        stream.seek(offset)
        value = stream.read(1)
        if not value:
            raise ValueError('Source changed during fixture creation.')
        stream.seek(offset)
        stream.write(bytes([value[0] ^ 1]))
    with (destination / names[2]).open('r+b') as stream:
        stream.truncate(size - 1)
    def identity(file):
        with file.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = identity(destination / names[0])
    if source.stat().st_size != size or identity(source) != expected:
        raise ValueError('Source changed during fixture creation; discard this output.')
    record = {
        'schema': 'deepbom.integrity_acceptance_fixtures.v1',
        'source_sha256': expected,
        'mutation_byte_offset': offset,
        'cases': [{'file': name, 'sha256': identity(destination / name),
                   'expected_full_hash_match': index == 0} for index, name in enumerate(names)],
        'boundary': 'Authored byte mutations of local copies. The offset is caller-selected; no claim that it targets a weight. This tests file-identity rejection, not parser robustness, signature verification or clinical behavior. Independently approve the baseline before using it as a control.'
    }
    (destination / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--byte-offset', type=int, required=True)
    args = parser.parse_args()
    generate(args.source, args.output_dir, args.byte_offset)
    print('Created three local copies and manifest.json. Original file unchanged.')
