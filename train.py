"""Train the contact model and then the motion model."""
from pathlib import Path
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from mix.train import main

    main()
