"""Extract a metre-scale InterVLA object mesh for a user-designed trajectory."""
import argparse
from pathlib import Path

from .common import RAW_ROOT
from .prepare import export_mesh


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=RAW_ROOT / 'object_mesh')
    parser.add_argument('--object', required=True, help='Original OBJ stem, e.g. Ukulele')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output exists: {args.output}')
    export_mesh(args.source / (args.object + '.obj'), args.output, 1.)
