from __future__ import annotations

import os

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def data_root() -> str:
    env = os.environ.get('IONIC_DATA', '').strip()
    if env:
        return os.path.abspath(env)
    lab = os.path.abspath(os.path.join(PKG, '..', '..', '..'))
    if os.path.isdir(os.path.join(lab, 'COSMIC2')) or os.path.isdir(os.path.join(lab, 'NeQuick')):
        return lab
    return os.path.join(PKG, 'data')


DATA = data_root()
