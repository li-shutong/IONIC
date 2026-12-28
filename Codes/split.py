from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ADAP = os.path.join(HERE, 'adap')
if ADAP not in sys.path:
    sys.path.insert(0, ADAP)
if os.path.join(HERE, 'lib') not in sys.path:
    sys.path.insert(0, os.path.join(HERE, 'lib'))

import days

DAYS = os.path.join(ADAP, 'split', '_days')
SPLIT = os.path.join(ADAP, 'split')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    code = days.main(argv + ['--source', 'iono', '--output-dir', DAYS])
    if code:
        return code
    return days.main(argv + [
        '--source', 'joint',
        '--output-dir', SPLIT,
        '--lock-days', DAYS,
    ])


if __name__ == '__main__':
    raise SystemExit(main())
