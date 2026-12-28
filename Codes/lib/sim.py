from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import csv
import json
import re
from contextlib import nullcontext
from datetime import datetime
from functools import lru_cache

import numpy as np
import torch

from paths import DATA as ROOT
from grid import HEIGHT_MAX_KM, HEIGHT_MIN_KM, N_HEIGHT, lonlat_to_xy, shift_ne_height

NE_SCALE = 1.0e11


def ne16_path(json_path: str) -> str:
    stem, _ext = os.path.splitext(json_path)
    return stem + '.ne16'


def load_ne(data: dict, json_path: str, dtype=np.float64):
    inline = data.get('electron_density')
    if isinstance(inline, list):
        return np.asarray(inline, dtype=dtype)
    name = data.get('electron_density_file') or os.path.basename(ne16_path(json_path))
    path = os.path.join(os.path.dirname(os.path.abspath(json_path)), name)
    shape = (int(data['n_lon']), int(data['n_lat']), int(data['n_height']))
    scale = float(data.get('ne_scale', NE_SCALE))
    packed = np.fromfile(path, dtype='<f2')
    if packed.size != shape[0] * shape[1] * shape[2]:
        raise ValueError(f'{path} 长度 {packed.size} 与网格 {shape} 不符')
    return packed.reshape(shape).astype(dtype, copy=False) * dtype(scale)

def rays_from_tec(tec_path: str) -> np.ndarray:
    lon0, lat0, lon1, lat1, tec = [], [], [], [], []
    with open(tec_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line[0] == '#':
                continue
            p = line.split()
            lon0.append(p[2])
            lat0.append(p[3])
            lon1.append(p[4])
            lat1.append(p[5])
            tec.append(p[6])
    if not lon0:
        return np.zeros((0, 9), dtype=np.float32)
    lon0 = np.asarray(lon0, np.float64)
    lat0 = np.asarray(lat0, np.float64)
    lon1 = np.asarray(lon1, np.float64)
    lat1 = np.asarray(lat1, np.float64)
    tec = np.asarray(tec, np.float64)
    x0, y0 = lonlat_to_xy(lon0, lat0)
    x1, y1 = lonlat_to_xy(lon1, lat1)
    z1 = HEIGHT_MAX_KM - HEIGHT_MIN_KM
    dx = x1 - x0
    dy = y1 - y0
    out = np.empty((lon0.shape[0], 9), dtype=np.float32)
    out[:, 0] = x0
    out[:, 1] = y0
    out[:, 2] = 0.0
    out[:, 3] = x1
    out[:, 4] = y1
    out[:, 5] = z1
    out[:, 6] = np.arctan2(dx, dy)
    out[:, 7] = np.arctan2(np.hypot(dx, dy), z1)
    out[:, 8] = tec
    return out

NE50_CACHE_DIR = os.path.join(ROOT, 'Train', 'ne100_cache')
_F107_TABLE = None
F107_TABLE_PATH = os.path.join(ROOT, 'NeQuick', 'Data', 'drivers.csv')


def parse_split_file(path: str):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            stem, tec_rel, json_rel = parts[0], parts[1], parts[2]
            rows.append(
                (
                    stem,
                    os.path.join(ROOT, tec_rel.replace('/', os.sep)),
                    os.path.join(ROOT, json_rel.replace('/', os.sep)),
                )
            )
    return rows


def timestamp_to_time(stem: str):
    m = re.match(r'^(\d{8}_\d{6})', stem)
    if not m:
        raise ValueError(f'无法解析时间戳: {stem}')
    dt = datetime.strptime(m.group(1), '%Y%m%d_%H%M%S')
    doy = float(dt.timetuple().tm_yday)
    hour = float(dt.hour) + dt.minute / 60.0 + dt.second / 3600.0
    return np.array([doy, hour], dtype=np.float32)


def f107_table() -> dict:
    global _F107_TABLE
    if _F107_TABLE is not None:
        return _F107_TABLE
    table = {}
    with open(F107_TABLE_PATH, 'r', encoding='utf-8') as f:
        lines = [line for line in f if line.strip() and not line.startswith('#')]
    for row in csv.DictReader(lines):
        key = (
            f'{int(row["year"]):04d}{int(row["month"]):02d}'
            f'{int(row["day"]):02d}{int(float(row["hour"])):02d}'
        )
        table[key] = float(row['f107'])
    if not table:
        raise RuntimeError(f'F10.7 表为空: {F107_TABLE_PATH}')
    _F107_TABLE = table
    return table


def timestamp_to_f107(stem: str) -> np.ndarray:
    m = re.match(r'^(\d{8})_(\d{2})', stem)
    if not m:
        raise ValueError(f'无法解析时间戳: {stem}')
    key = m.group(1) + m.group(2)
    table = f107_table()
    if key not in table:
        raise KeyError(f'drivers.csv 没有 {key} 的 F10.7')
    return np.array([table[key]], dtype=np.float32)


def parse_tec_header(tec_path: str) -> tuple[float, float]:
    scale = 1.0
    hm_shift = 0.0
    with open(tec_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('# scale='):
                scale = float(line.split('=', 1)[1])
            elif line.startswith('# hm_shift_km='):
                hm_shift = float(line.split('=', 1)[1])
            elif line and not line.startswith('#'):
                break
    return scale, hm_shift


def _ne50_cache_path(json_path: str) -> str:
    rel = os.path.relpath(os.path.abspath(json_path), ROOT)
    rel = rel.replace(':', '').replace('\\', '__').replace('/', '__')
    return os.path.join(NE50_CACHE_DIR, rel + '.npy')


def _density_from_json(json_path: str) -> np.ndarray:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    ne = load_ne(data, json_path, dtype=np.float32)
    ne = np.clip(ne, 0.0, None)
    out_h = N_HEIGHT
    if ne.shape[2] != out_h:
        h_src = np.asarray(data['height_km'], dtype=np.float32)
        h_dst = np.linspace(float(h_src[0]), float(h_src[-1]), out_h, dtype=np.float32)
        nx, ny = ne.shape[0], ne.shape[1]
        ne2d = ne.reshape(nx * ny, -1)
        ne_out = np.empty((nx * ny, out_h), dtype=np.float32)
        for i in range(nx * ny):
            ne_out[i] = np.interp(h_dst, h_src, ne2d[i])
        ne = ne_out.reshape(nx, ny, out_h)
    return np.ascontiguousarray(ne)


@lru_cache(maxsize=64)
def _load_density_cached(json_path: str) -> np.ndarray:
    cache_path = _ne50_cache_path(json_path)
    if os.path.isfile(cache_path):
        cached = np.load(cache_path)
        if cached.shape[-1] == N_HEIGHT and np.isfinite(cached).all():
            return cached
        try:
            os.remove(cache_path)
        except OSError:
            pass
    ne = _density_from_json(json_path)
    if not np.isfinite(ne).all():
        raise ValueError(f'密度含非有限值: {json_path}')
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + f'.{os.getpid()}.tmp.npy'
    try:
        np.save(tmp, ne)
        os.replace(tmp, cache_path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return ne


def load_density(json_path: str) -> np.ndarray:
    return _load_density_cached(os.path.normpath(os.path.abspath(json_path)))


def load_density_native(json_path: str):
    json_path = os.path.normpath(os.path.abspath(json_path))
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    ne = np.clip(load_ne(data, json_path, dtype=np.float32), 0.0, None)
    if not np.isfinite(ne).all():
        raise ValueError(f'密度含非有限值: {json_path}')
    height = np.asarray(data['height_km'], dtype=np.float32)
    if int(height.shape[0]) != int(ne.shape[-1]):
        raise ValueError(f'{json_path} height_km {height.shape} 对不上 ne {ne.shape}')
    return np.ascontiguousarray(ne), height


def density_for_tec(json_path: str, tec_path: str) -> np.ndarray:
    ne = load_density(json_path)
    scale, hm_shift = parse_tec_header(tec_path)
    if abs(hm_shift) > 1e-9:
        h = np.linspace(HEIGHT_MIN_KM, HEIGHT_MAX_KM, ne.shape[2], dtype=np.float32)
        ne = shift_ne_height(ne, h, hm_shift)
    return ne * np.float32(scale)


def make_grad_scaler(device):
    try:
        return torch.amp.GradScaler(device.type)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler()


def resolve_amp(device: torch.device, enabled: bool):
    if not enabled or device.type != 'cuda':
        return None, None
    major, _minor = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, make_grad_scaler(device)


def autocast_ctx(device: torch.device, amp_dtype):
    if amp_dtype is None:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
    except TypeError:
        return torch.cuda.amp.autocast(dtype=amp_dtype)
