from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'train'))
sys.path.insert(0, os.path.join(HERE, 'lib'))
sys.path.insert(0, os.path.join(HERE, 'model'))

from decoder import main


if __name__ == '__main__':
    argv = sys.argv[1:]
    if '--ckpt-dir' not in argv:
        argv += ['--ckpt-dir', os.path.join(HERE, 'train', 'checkpoints', 'dec', 'column')]
    if '--head' not in argv:
        argv += ['--head', 'column']
    raise SystemExit(main(argv))
