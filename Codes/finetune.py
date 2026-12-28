from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ADAP = os.path.join(HERE, 'adap')
if ADAP not in sys.path:
    sys.path.insert(0, ADAP)
if os.path.join(HERE, 'lib') not in sys.path:
    sys.path.insert(0, os.path.join(HERE, 'lib'))
if os.path.join(HERE, 'model') not in sys.path:
    sys.path.insert(0, os.path.join(HERE, 'model'))

from tune import launch_solar


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--dec' not in argv:
        argv += ['--dec', os.path.join(HERE, 'train', 'checkpoints', 'dec', 'column', 'best.pt')]
    if '--dec-head' not in argv:
        argv += ['--dec-head', 'column']
    return launch_solar('joint', argv, here=ADAP)


if __name__ == '__main__':
    raise SystemExit(main())
