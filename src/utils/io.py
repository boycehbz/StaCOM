from datetime import datetime

from pathlib import Path

from zoneinfo import ZoneInfo

import pickle
import tempfile

from mix.paths import DATA_FOLDER, ROOT
from utils.storage import SLOTS, sha256, write_json

DATA = DATA_FOLDER / 'smplx/core4d/repaired_bodies'

MOTION = ROOT / 'output/mix_result/motion/slot_assignment'

TOUCH = ROOT / 'output/mix_result/touch/baseline'

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')

class NumpyCompatibleUnpickler(pickle.Unpickler):
    """Read the delivered NumPy 2 pickle in the existing NumPy 1 environment."""
    def find_class(self, module, name):
        return super().find_class(module.replace('numpy._core', 'numpy.core'), name)

def atomic_npz(path, **values):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **values)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
