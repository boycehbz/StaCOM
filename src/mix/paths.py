"""Read archived asset references using the paths of the current checkout."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1]
ROOT = SOURCE_ROOT.parent if SOURCE_ROOT.name == 'src' else SOURCE_ROOT
DATA_FOLDER = Path(os.environ.get('STACOM_DATA_FOLDER', ROOT / 'data')).expanduser().resolve()
SOURCE_FOLDERS = {'aitviewer_core', 'configs', 'mix', 'model', 'preprocessing', 'tools', 'utils'}


def source_environment():
    python_path = os.pathsep.join(filter(None, (str(SOURCE_ROOT), os.environ.get('PYTHONPATH', ''))))
    return dict(os.environ, PYTHONPATH=python_path)


def omomo_raw_folder(data_folder=DATA_FOLDER):
    folder = data_folder / 'omomo_stacom'
    legacy = folder / 'data'
    if legacy.is_dir() and not (folder / 'captured_objects').is_dir():
        return legacy
    return folder


def halpe_regressor_path(data_folder=DATA_FOLDER):
    name = 'J_regressor_halpe_smplx.npy'
    packaged = omomo_raw_folder(data_folder) / name
    legacy = data_folder / name
    return legacy if not packaged.is_file() and legacy.is_file() else packaged


def training_cache(stage, data_folder=DATA_FOLDER):
    folder = Path(data_folder).resolve()
    base = ROOT / 'output/mix_result'
    if folder != (ROOT / 'data').resolve():
        key = hashlib.sha256(os.fsencode(folder)).hexdigest()[:16]
        base = base / 'cache/datasets' / key
    return base / stage / 'cache'


@lru_cache(maxsize=1)
def asset_moves():
    moves = json.loads((SOURCE_ROOT / 'mix/compatibility/legacy_asset_paths.json').read_text())
    return dict(sorted(moves.items(), key=lambda item: len(item[0]), reverse=True))


def translated_path(relative, moves):
    for old, new in moves:
        if relative == old or relative.startswith(old + '/'):
            return new + relative[len(old):]
    return relative


@lru_cache(maxsize=1)
def archived_data_roots():
    # Prepared manifests can carry absolute paths from the machine that
    # produced them. Match only the known dataset trees, at directory boundaries.
    moves = {old: new for old, new in asset_moves().items() if new.startswith('data/')}
    moves.update((new, new) for new in list(moves.values()))
    return sorted(moves.items(), key=lambda item: len(item[0]), reverse=True)


@lru_cache(maxsize=1)
def roots():
    marker = ROOT / '.asset-origin.json'
    prefixes = {'@repo/', str(ROOT) + '/', str(SOURCE_ROOT) + '/'}
    if marker.is_file():
        prefixes.add(json.loads(marker.read_text()).rstrip('/') + '/')
    return tuple(sorted(prefixes, key=len, reverse=True))


def rebase(value, prefixes=None):
    if prefixes is None:
        prefixes = roots()
    if isinstance(value, str):
        if DATA_FOLDER != ROOT / 'data' and (value == str(DATA_FOLDER) or value.startswith(str(DATA_FOLDER) + '/')):
            return value
        for prefix in prefixes:
            if value.startswith(prefix):
                relative = translated_path(value[len(prefix):], asset_moves().items())
                folder = relative.partition('/')[0]
                if folder == 'data':
                    return str(DATA_FOLDER / Path(relative).relative_to('data'))
                base = SOURCE_ROOT if folder in SOURCE_FOLDERS else ROOT
                return str(base / relative)
        if value.startswith('data/'):
            return str(DATA_FOLDER / Path(value).relative_to('data'))
        if value.startswith('/'):
            for old, new in archived_data_roots():
                _, match, suffix = (value + '/').rpartition('/' + old + '/')
                if match:
                    return str(DATA_FOLDER / Path(new).relative_to('data') / suffix.rstrip('/'))
    elif isinstance(value, dict):
        return {rebase(k, prefixes): rebase(v, prefixes) for k, v in value.items()}
    elif isinstance(value, list):
        return [rebase(v, prefixes) for v in value]
    return value
