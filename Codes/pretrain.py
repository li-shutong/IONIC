from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'lib'))
sys.path.insert(0, os.path.join(HERE, 'model'))
sys.path.insert(0, os.path.join(HERE, 'train'))

from pretrain import main


if __name__ == '__main__':
    argv = sys.argv[1:]
    if '--dec' not in argv:
        argv += ['--dec', os.path.join(HERE, 'train', 'checkpoints', 'dec', 'column', 'best.pt')]
    if '--dec-head' not in argv:
        argv += ['--dec-head', 'column']
    raise SystemExit(main(argv))
