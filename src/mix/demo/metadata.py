"""Locate working inputs for the separate contact and motion demo commands."""
from hashlib import sha256
import os
from pathlib import Path


def metadata_dir(folder):
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    key = sha256(os.fsencode(Path(folder).resolve())).hexdigest()
    return cache / 'stacom' / 'demo' / key


def metadata_file(folder, name):
    folder = Path(folder).resolve()
    target = metadata_dir(folder) / name
    if target.is_file():
        return target
    # Historical exports kept stage inputs next to the video or in a mirrored tree.
    for parent in (folder, *folder.parents):
        candidate = parent / 'metadata' / folder.relative_to(parent) / name
        if candidate.is_file():
            return candidate
    legacy = folder / name
    return legacy if legacy.is_file() else target
