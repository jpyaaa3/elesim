"""Restore GPU2 archive payloads under a new empty destination, then verify every entry."""
import argparse
import hashlib
import json
import os
import stat
from pathlib import Path, PurePosixPath


def relative(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe archive path: {value}')
    return path


def restore(destination):
    archive = Path(__file__).resolve().parent
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = json.loads((archive / 'manifest.json').read_text())
    for row in rows:
        source = archive / relative(row['stored'])
        if not source.resolve().is_relative_to(archive / 'files') or source.is_symlink():
            raise ValueError('Invalid stored file')
        data = source.read_bytes()
        target = destination / relative(row['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.resolve() != target.parent or os.path.lexists(target):
            raise ValueError(f'Unsafe or duplicate destination: {target}')
        if row['kind'] == 'symlink':
            link = os.fsdecode(data)
            relative(link)
            target.symlink_to(link)
        elif row['kind'] == 'file' and row['mode'] & ~0o777 == 0:
            target.write_bytes(data)
            target.chmod(row['mode'])
        else:
            raise ValueError('Unsupported entry')
    for row in rows:
        target = destination / relative(row['path'])
        meta = target.lstat()
        if row['kind'] == 'symlink':
            assert stat.S_ISLNK(meta.st_mode)
            data = os.fsencode(os.readlink(target))
        else:
            assert stat.S_ISREG(meta.st_mode)
            data = target.read_bytes()
        if (len(data) != row['size'] or stat.S_IMODE(meta.st_mode) != row['mode']
                or hashlib.sha256(data).hexdigest() != row['sha256']
                or hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != row['git_blob']):
            raise ValueError(f'Restored file differs from GPU2: {target}')
    print(f'Verified {len(rows)} paths and {len({r["sha256"] for r in rows})} unique payloads.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    restore(parser.parse_args().destination.absolute())
