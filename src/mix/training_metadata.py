"""Public names for training metadata; keep tensor keys and sealed cache bytes stable."""
import json
import re
from functools import lru_cache

from mix.paths import SOURCE_ROOT
from utils.storage import write_json

_WORD = re.compile(r'[A-Za-z0-9_]+')
_PREFIXES = ('gt_rollout_', 'pred_rollout_')
_METADATA = ('model_version', 'model_config', 'training_stage', 'amp_format', 'config',
             'training_manifest', 'epoch_loss_sums', 'epoch_loss_counts', 'history')


@lru_cache(maxsize=2)
def _dictionary(reverse):
    names = json.loads((SOURCE_ROOT / 'mix/compatibility/legacy_training_names.json').read_text())
    if len(set(names.values())) != len(names):
        raise ValueError('Training names must be one-to-one')
    return {v: k for k, v in names.items()} if reverse else names


@lru_cache(maxsize=8192)
def _text(text, reverse):
    # Paths are physical references. Preserve them in both directions.
    if text.startswith(('/', '@repo/', 'data/', 'output/')):
        return text
    aliases = _dictionary(reverse)

    def word(match):
        name = match.group()
        for prefix in _PREFIXES:
            if name.startswith(prefix):
                suffix = name[len(prefix):]
                return prefix + aliases.get(suffix, suffix)
        return aliases.get(name, name)

    return _WORD.sub(word, text)


def names(value, reverse=False):
    if isinstance(value, str):
        return _text(value, reverse)
    if isinstance(value, dict):
        result = {names(k, reverse): names(v, reverse) for k, v in value.items()}
        if len(result) != len(value):
            raise ValueError('Two different training metrics have the same name')
        return result
    if isinstance(value, list):
        return [names(item, reverse) for item in value]
    return value


def write_report(path, value):
    write_json(path, names(value))


def pack_checkpoint(checkpoint):
    result = dict(checkpoint, metadata_format='functional_names')
    for key in _METADATA:
        if key in result:
            result[key] = names(result[key])
    return result


def unpack_checkpoint(checkpoint):
    if checkpoint.get('metadata_format') != 'functional_names':
        return checkpoint
    result = dict(checkpoint)
    result.pop('metadata_format')
    for key in _METADATA:
        if key in result:
            result[key] = names(result[key], reverse=True)
    return result
