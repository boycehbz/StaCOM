"""Start the contact point visualization demo."""
from pathlib import Path
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from mix.demo.visualize_contacts import main

    main()
