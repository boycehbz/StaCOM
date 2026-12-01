"""Generate videos from an object mesh and trajectory or a recorded Core4D sequence."""
from pathlib import Path
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from mix.demo.recorded import main

    main()
