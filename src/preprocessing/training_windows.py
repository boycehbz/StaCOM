"""Build shared training inputs once after converting Core4D and OMOMO."""
from preprocessing.core4d.motion_windows import build
from preprocessing.omomo.windows import build_windows


if __name__ == '__main__':
    build()
    build_windows()
