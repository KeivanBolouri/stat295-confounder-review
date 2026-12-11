"""Recreate the submitted ZIP from the versioned STAT295_Code directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def main():
    script_dir = Path(__file__).resolve().parent
    manifest = json.loads((script_dir / 'submission_files.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=script_dir.parent / manifest['archive'])
    args = parser.parse_args()
    root = script_dir.parent
    target = args.out.resolve()

    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() == manifest['archive_sha256']:
            print(f'Verified {target}')
            return
        parser.error(f'A different file already exists at {target}')

    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for entry in manifest['files']:
                name = entry['path']
                data = (root / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != entry['sha256']:
                    raise ValueError(f'Source checksum differs for {name}')
                info = ZipInfo(name, tuple(entry.get('time', manifest['default_time'])))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != manifest['archive_sha256']:
            raise ValueError('Archive checksum differs from the submission')
        os.replace(temporary, target)
        print(f'Created and verified {target}')
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
