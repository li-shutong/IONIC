from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
LIB = os.path.join(PKG, 'lib')
MODEL = os.path.join(PKG, 'model')
for _p in (LIB, MODEL, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from paths import DATA as ROOT

import argparse
import json
import re
from collections import namedtuple
from datetime import datetime, timedelta, timezone

import numpy as np
from tqdm import tqdm

IONO_SPLIT = os.path.join(HERE, 'split', '_days')
MIN_POINTS = 8

OMNI_DIR = os.path.join(ROOT, 'OMNI', 'data', 'omni_30min_json')
OLD_RAY_DIRS = frozenset(('prepared_probe', 'prepared_2024'))
SPLIT_NAMES = ('train', 'val', 'test')
RATIOS = (0.7, 0.2, 0.1)


MERIDIAN_STATIONS = (
    ('漠河', 52.97, 122.52, False, frozenset()),
    ('北京昌平回龙观', 40.07, 116.26, False, frozenset()),
    ('儋州', 19.51, 109.58, False, frozenset()),
    ('武汉黄陂', 30.52, 114.36, False, frozenset()),
    ('重庆沙坪坝', 29.51, 106.42, False, frozenset()),
    ('广州天河', 23.14, 113.36, False, frozenset()),
    ('蒲江', 30.19, 103.36, False, frozenset()),
    ('桂林叠彩', 25.31, 110.30, False, frozenset()),
    ('大理宾川', 25.83, 100.46, False, frozenset()),
    ('榆中', 35.87, 104.15, False, frozenset()),
    ('库尔勒', 41.76, 86.17, False, frozenset()),
    ('博罗', 23.17, 114.29, False, frozenset()),
    ('威海文登', 37.20, 122.05, False, frozenset()),
    ('那曲色尼', 31.48, 92.06, False, frozenset()),
    ('满洲里北区', 49.56, 117.52, False, frozenset()),
    ('公主岭', 43.51, 124.82, False, frozenset()),
)
_SAO_NAME = re.compile(r'STP_(\d{14})_V(\d+)\.(\d+)\.SAO$', re.IGNORECASE)
_SAO_NUM3 = re.compile(r'-?\d+\.\d{3}')
_PAIR_FIELDS = ('day', 'stem', 'station', 'tec', 'f107', 'iono', 'lat', 'lon')
Pair = namedtuple('Pair', _PAIR_FIELDS)

def log(msg):
    print(msg, flush=True)


def iono():
    import data
    return data


def hp():
    import data
    return data


def as_rel(path):
    path = os.path.abspath(path)
    try:
        rel = os.path.relpath(path, ROOT)
    except ValueError:
        return path.replace('\\', '/')
    if rel.startswith('..'):
        return path.replace('\\', '/')
    return rel.replace('\\', '/')


def station_root(name):
    roots = []
    env = os.environ.get('IONIC_IONOSONDE', '').strip()
    if env:
        roots.append(env)
    roots.append(os.path.join(ROOT, 'ionosonde'))
    for base in roots:
        path = os.path.join(base, name)
        if os.path.isdir(path):
            return path
    return os.path.join(roots[0], name)


def as_abs(stored):
    stored = stored.replace('/', os.sep)
    if os.path.isabs(stored):
        path = os.path.normpath(stored)
        if os.path.exists(path):
            return path
        parts = path.split(os.sep)
        for marker, env_name, folder in (
            ('ionosonde', 'IONIC_IONOSONDE', 'ionosonde'),
            ('子午工程', 'IONIC_IONOSONDE', 'ionosonde'),
        ):
            if marker not in parts:
                continue
            tail = parts[parts.index(marker) + 1:]
            roots = []
            env = os.environ.get(env_name, '').strip()
            if env:
                roots.append(env)
            roots.append(os.path.join(ROOT, folder))
            for root in roots:
                cand = os.path.normpath(os.path.join(root, *tail))
                if os.path.exists(cand):
                    return cand
        return path
    return os.path.normpath(os.path.join(ROOT, stored))


def _token(text):
    text = str(text)
    if any(ch.isspace() for ch in text):
        raise RuntimeError(f'字段里有空格，名单按列存放不下: {text}')
    return text


def list_npz(tec_dir, year):
    root = os.path.abspath(tec_dir)
    if os.path.basename(root) in OLD_RAY_DIRS:
        raise RuntimeError(f'旧射线目录已屏蔽: {root}')
    prep = root if os.path.basename(root) == 'prepared' else os.path.join(root, 'prepared')
    if os.path.basename(prep) in OLD_RAY_DIRS:
        raise RuntimeError(f'旧射线目录已屏蔽: {prep}')
    if not os.path.isdir(prep):
        raise RuntimeError(f'没有预处理射线: {prep}')
    prefix = '' if str(year) in ('0', 'all', '') else str(year)
    found = {}
    for name in os.listdir(prep):
        if not (len(name) == 12 and name.endswith('.npz') and name[:8].isdigit()):
            continue
        if prefix and not name.startswith(prefix):
            continue
        found[name[:8]] = os.path.join(prep, name)
    return dict(sorted(found.items()))


def _sao_index(root, thin30):
    best = {}
    if not os.path.isdir(root):
        return best
    for base, _dirs, files in os.walk(root):
        for name in files:
            matched = _SAO_NAME.search(name)
            if matched is None:
                continue
            key = matched.group(1)
            if thin30 and int(key[10:12]) not in (0, 30):
                continue
            ver = (int(matched.group(2)), int(matched.group(3)))
            prev = best.get(key)
            if prev is None or ver > prev[0]:
                best[key] = (ver, os.path.join(base, name))
    return {key: path for key, (_ver, path) in best.items()}


def _sao_profile_ok(gt_h, gt_ne):
    h = np.asarray(gt_h, dtype=np.float64)
    ne = np.asarray(gt_ne, dtype=np.float64)
    ok = np.isfinite(h) & np.isfinite(ne) & (ne > 0.0)
    if int(ok.sum()) < 10:
        return False
    hs, ns = h[ok], ne[ok]
    if hs.max() - hs.min() < 150.0:
        return False
    k = int(np.argmax(ns))
    if not (150.0 <= hs[k] <= 600.0):
        return False
    fo_p = float(np.sqrt(ns[k] / 1.24e10))
    return 2.0 <= fo_p <= 15.0


def _parse_sao_loose(path):
    parser = hp()
    text = open(path, 'r', encoding='ascii', errors='replace').read().replace('\r\n', '\n').replace('\r', '\n')
    counts = parser._sao_index(text)
    n51, n52 = counts[50], counts[51]
    if n51 <= 0 or n52 <= 0:
        raise ValueError('SAO 无 51/52 组')
    nums = []
    for line in reversed(text.split('\n')):
        if not line.strip():
            continue
        nums[:0] = _SAO_NUM3.findall(line)
        if len(nums) >= n51 + n52:
            break
    if len(nums) < n51 + n52:
        raise ValueError('SAO 尾部 3 位小数 token 不足')
    nums = nums[-(n51 + n52):]
    h = np.asarray([float(x) for x in nums[:n51]])
    fp = np.asarray([float(x) for x in nums[n51:]])
    ok = (h > 0) & (h < 2000.0) & (fp > 0.05) & (fp < 40.0)
    h, fp = h[ok], fp[ok]
    if h.size < 10:
        raise ValueError('SAO 51/52 组有效点太少')
    ne = 1.24e10 * fp ** 2
    order = np.argsort(h)
    h, ne = h[order], ne[order]
    k = int(np.argmax(ne))
    return h, ne, float(h[k]), float(np.sqrt(ne[k] / 1.24e10))


def load_profile(path, lat, lon):
    try:
        gt_h, gt_ne, hm_g, fo_g = hp().parse_sao(path)
    except (OSError, ValueError):
        try:
            gt_h, gt_ne, hm_g, fo_g = _parse_sao_loose(path)
        except (OSError, ValueError):
            return None
    if not _sao_profile_ok(gt_h, gt_ne):
        return None
    gt_h = np.asarray(gt_h, dtype=np.float64)
    gt_ne = np.asarray(gt_ne, dtype=np.float64)
    if not (1.0 <= fo_g <= 20.0) or not (100.0 <= hm_g <= 700.0):
        im = int(np.argmax(gt_ne))
        fo_g = float(np.sqrt(gt_ne[im] / 1.24e10))
        hm_g = float(gt_h[im])
    return gt_h, gt_ne, float(hm_g), float(fo_g)


def _sao_candidates(npz_of):
    found = []
    for name, lat, lon, thin30, exclude in MERIDIAN_STATIONS:
        root = station_root(name)
        if not os.path.isdir(root):
            log(f'没有垂测目录，跳过: {root}')
            continue
        log(f'索引 {name}')
        index = _sao_index(root, thin30)
        for key, path in index.items():
            day = key[:8]
            if day in exclude or day not in npz_of:
                continue
            found.append({
                'day': day,
                'stem': f'{day}_{key[8:]}',
                'station': name,
                'lat': float(lat),
                'lon': float(lon),
                'path': path,
            })
    return found


def find_f107(stem, span_min, cache):
    matched = re.match(r'^(\d{8})_(\d{6})$', stem)
    if matched is None:
        return None
    dt = datetime.strptime(matched.group(1) + matched.group(2), '%Y%m%d%H%M%S')
    for lag in range(0, int(span_min) + 1, 30):
        signs = (0,) if lag == 0 else (-1, 1)
        for sign in signs:
            tick = dt + timedelta(minutes=sign * lag)
            key = (
                f'{tick.year:04d}-{tick.month:02d}-{tick.day:02d}_'
                f'{tick.hour:02d}-{(tick.minute // 30) * 30:02d}-00'
            )
            if key not in cache:
                path = os.path.join(OMNI_DIR, key + '.json')
                keep = None
                if os.path.isfile(path):
                    try:
                        with open(path, 'r', encoding='utf-8') as f:
                            raw = json.load(f).get('F10.7')
                        if raw is not None and np.isfinite(float(raw)) and float(raw) > 0.0:
                            keep = path
                    except (OSError, ValueError, json.JSONDecodeError):
                        keep = None
                cache[key] = keep
            if cache[key] is not None:
                return cache[key]
    return None


def read_kp(stem, cache):
    key = f'{stem[:4]}-{stem[4:6]}-{stem[6:8]}_{stem[9:11]}-00-00'
    if key not in cache:
        path = os.path.join(OMNI_DIR, key + '.json')
        val = None
        if os.path.isfile(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    val = float(json.load(f)['Kp'])
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                val = None
        cache[key] = val
    return cache[key]


def _is_cosmic_row(row):
    return str(row.iono).replace('\\', '/').lower().endswith('.tar.gz')


def find_cosmic_pairs(npz_of, window_min, top_vtec, min_rays, kp_max, f107_span, min_points):
    pairs = []
    skipped = {'无包': 0, '峰外': 0, '剖面': 0, '磁暴': 0, '无F10.7': 0, '射线不足': 0, '立方': 0}
    f107_cache = {}
    kp_cache = {}
    n_file = 0
    bar = tqdm(
        sorted(npz_of), desc='掩星配对', unit='天', file=sys.stderr,
        ascii=True, dynamic_ncols=True, mininterval=0.5,
    )
    for day in bar:
        tar = iono().cosmic_tar(day)
        if not os.path.isfile(tar):
            skipped['无包'] += 1
            continue
        try:
            profs, n_day = iono().load_occultations(day, min_points)
        except (OSError, ValueError) as exc:
            skipped['剖面'] += 1
            log(f'  读掩星失败 {day}: {exc}')
            continue
        n_file += n_day
        if not profs:
            continue
        try:
            day_rays = iono().load_day(npz_of[day])
            iono().apply_top_day(day_rays, top_vtec)
        except (OSError, ValueError) as exc:
            skipped['立方'] += len(profs)
            log(f'  读立方失败 {day}: {exc}')
            continue
        for prof in profs:
            if not bool(prof.get('peak_in')):
                skipped['峰外'] += 1
                continue
            stem = prof['when'].strftime('%Y%m%d_%H%M%S')
            if kp_max < 9.0:
                kp = read_kp(stem, kp_cache)
                if kp is not None and kp >= kp_max:
                    skipped['磁暴'] += 1
                    continue
            f107_path = find_f107(stem, f107_span, f107_cache)
            if f107_path is None:
                skipped['无F10.7'] += 1
                continue
            rays = iono().rays_from_day(day_rays, prof['when'], window_min)
            if int(rays.shape[0]) < int(min_rays):
                skipped['射线不足'] += 1
                continue
            name = str(prof['name'])
            if any(ch.isspace() for ch in name):
                skipped['剖面'] += 1
                continue
            pairs.append(Pair(
                day, stem, name, npz_of[day], f107_path, tar,
                float(prof['peak_lat']), float(prof['peak_lon']),
            ))
        del day_rays
        bar.set_postfix(kept=len(pairs), files=n_file)
    bar.close()
    pairs.sort(key=lambda row: (row.day, row.stem, row.station))
    return pairs, skipped, n_file


def find_iono_pairs(npz_of, window_min, top_vtec, min_rays, kp_max, f107_span):
    candidates = _sao_candidates(npz_of)
    by_day = {}
    for item in candidates:
        by_day.setdefault(item['day'], []).append(item)
    pairs = []
    per_station = {}
    skipped = {'剖面': 0, '磁暴': 0, '无F10.7': 0, '射线不足': 0, '立方': 0}
    f107_cache = {}
    kp_cache = {}
    bar = tqdm(
        sorted(by_day), desc='配对', unit='天', file=sys.stderr,
        ascii=True, dynamic_ncols=True, mininterval=0.5,
    )
    for day in bar:
        try:
            day_rays = iono().load_day(npz_of[day])
            iono().apply_top_day(day_rays, top_vtec)
        except (OSError, ValueError) as exc:
            skipped['立方'] += len(by_day[day])
            log(f'  读立方失败 {day}: {exc}')
            continue
        for item in by_day[day]:
            if kp_max < 9.0:
                kp = read_kp(item['stem'], kp_cache)
                if kp is not None and kp >= kp_max:
                    skipped['磁暴'] += 1
                    continue
            f107_path = find_f107(item['stem'], f107_span, f107_cache)
            if f107_path is None:
                skipped['无F10.7'] += 1
                continue
            prof = load_profile(item['path'], item['lat'], item['lon'])
            if prof is None:
                skipped['剖面'] += 1
                continue
            when = datetime.strptime(item['stem'], '%Y%m%d_%H%M%S').replace(tzinfo=timezone.utc)
            rays = iono().rays_from_day(day_rays, when, window_min)
            if int(rays.shape[0]) < int(min_rays):
                skipped['射线不足'] += 1
                continue
            pairs.append(Pair(
                item['day'], item['stem'], item['station'], npz_of[day],
                f107_path, item['path'], item['lat'], item['lon'],
            ))
            per_station[item['station']] = per_station.get(item['station'], 0) + 1
        del day_rays
    bar.close()
    pairs.sort(key=lambda row: (row.day, row.station, row.stem, row.iono))
    return pairs, skipped, per_station


def find_pairs(source, npz_of, window_min, top_vtec, min_rays, kp_max, f107_span, min_points):
    iono_pairs, iono_skip, per_station = [], {}, {}
    cosmic_pairs, cosmic_skip, n_file = [], {}, 0
    if source in ('iono', 'joint'):
        iono_pairs, iono_skip, per_station = find_iono_pairs(
            npz_of, window_min, top_vtec, min_rays, kp_max, f107_span,
        )
    if source in ('cosmic', 'joint'):
        cosmic_pairs, cosmic_skip, n_file = find_cosmic_pairs(
            npz_of, window_min, top_vtec, min_rays, kp_max, f107_span, min_points,
        )
        per_station = dict(per_station)
        per_station['COSMIC'] = len(cosmic_pairs)
    skipped = {}
    for table in (iono_skip, cosmic_skip):
        for key, val in table.items():
            skipped[key] = skipped.get(key, 0) + val
    pairs = iono_pairs + cosmic_pairs
    pairs.sort(key=lambda row: (row.day, row.station, row.stem, row.iono))
    return pairs, skipped, per_station, n_file


def split_days(days, seed, ratios=RATIOS):
    days = list(days)
    if not days:
        return [], [], []
    rng = np.random.default_rng(int(seed))
    by_month = {}
    for day in days:
        by_month.setdefault(day[4:6], []).append(day)
    train, val, test = [], [], []
    for month in sorted(by_month):
        group = list(by_month[month])
        order = rng.permutation(len(group))
        used = [group[i] for i in order]
        n = len(used)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        train.extend(used[:n_train])
        val.extend(used[n_train:n_train + n_val])
        test.extend(used[n_train + n_val:])
    return train, val, test


def _meta_from_line(line):
    meta = {}
    for tok in line[1:].split():
        if '=' not in tok:
            continue
        key, val = tok.split('=', 1)
        meta[key] = val
    return meta


def read_list(path):
    if not os.path.isfile(path):
        return [], {}
    rows = []
    meta = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('#'):
                meta.update(_meta_from_line(line))
                continue
            parts = line.split()
            if len(parts) != len(_PAIR_FIELDS):
                raise RuntimeError(f'列数不对 ({len(parts)}): {path}')
            day, stem, station, tec, f107, iono_path, lat, lon = parts
            rows.append(Pair(
                day, stem, station, as_abs(tec), as_abs(f107), as_abs(iono_path),
                float(lat), float(lon),
            ))
    return rows, meta


def write_list(path, rows, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = ' '.join(f'{key}={meta[key]}' for key in meta)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {header}\n')
        f.write('# day stem station tec_path f107_path iono_path lat lon\n')
        for row in rows:
            f.write(
                f'{_token(row.day)} {_token(row.stem)} {_token(row.station)} '
                f'{_token(as_rel(row.tec))} {_token(as_rel(row.f107))} {_token(as_rel(row.iono))} '
                f'{row.lat:.4f} {row.lon:.4f}\n'
            )


def _num_text(value):
    value = float(value)
    if value == int(value):
        return str(int(value))
    return str(value)


def _load_day_map(split_dir):
    assigned = {}
    if not split_dir or not os.path.isdir(split_dir):
        return assigned
    for name in SPLIT_NAMES:
        rows, _meta = read_list(os.path.join(split_dir, f'{name}.txt'))
        for row in rows:
            assigned.setdefault(row.day, name)
    return assigned


def assign_days(pairs, out_dir, seed, lock_dir=None):
    buckets = {name: [] for name in SPLIT_NAMES}
    if lock_dir:
        assigned = _load_day_map(lock_dir)
        if not assigned:
            log(f'锁目录是空的: {lock_dir}')
            return buckets, 0, 0
        dropped = 0
        for row in pairs:
            name = assigned.get(row.day)
            if name is None:
                dropped += 1
                continue
            buckets[name].append(row)
        n_locked = len({row.day for rows in buckets.values() for row in rows})
        if dropped:
            log(f'不在锁里的天丢掉 {dropped} 条')
        return buckets, n_locked, 0
    assigned = _load_day_map(out_dir)
    known = set(assigned)
    fresh = sorted({row.day for row in pairs if row.day not in known})
    for name, days in zip(SPLIT_NAMES, split_days(fresh, seed)):
        for day in days:
            assigned[day] = name
    for row in pairs:
        buckets[assigned[row.day]].append(row)
    n_locked = len(known & {row.day for row in pairs})
    return buckets, n_locked, len(fresh)


def knob(meta, key, default, cast=float):
    if not meta or key not in meta or meta[key] == '':
        return cast(default)
    return cast(meta[key])


def _read_f107_value(path):
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f).get('F10.7')
    if raw is None or not np.isfinite(float(raw)) or float(raw) <= 0.0:
        return None
    return np.array([float(raw)], dtype=np.float32)


def _make_sample(row, rays, prof, f107):
    gt_h, gt_ne, hm_g, fo_g = prof
    return {
        'kind': iono().KIND_IONO,
        'stem': row.stem,
        'name': f'{row.station}/{os.path.basename(row.iono)}',
        'rays': rays,
        'time': iono().timestamp_to_time(row.stem),
        'f107': f107,
        'peak_lon': np.float32(row.lon),
        'peak_lat': np.float32(row.lat),
        'peak_nm': np.float32((fo_g if 1.0 <= fo_g <= 20.0 else 3.0) ** 2 * 1.24e10),
        'peak_hm': np.float32((hm_g if 100.0 <= hm_g <= 700.0 else 300.0)),
        'peak_in': True,
        'iono_lon': np.full(len(gt_h), row.lon, dtype=np.float32),
        'iono_lat': np.full(len(gt_h), row.lat, dtype=np.float32),
        'iono_h': np.asarray(gt_h, dtype=np.float32),
        'iono_ne': np.asarray(gt_ne, dtype=np.float32),
        **iono()._empty_profile(),
        **iono()._empty_ext(),
    }


def _make_cosmic_sample(row, rays, prof, f107):
    return {
        'kind': iono().KIND_COSMIC,
        'stem': row.stem,
        'name': f'COSMIC/{row.station}',
        'rays': rays,
        'time': iono().timestamp_to_time(row.stem),
        'f107': f107,
        'peak_lon': np.float32(prof['peak_lon']),
        'peak_lat': np.float32(prof['peak_lat']),
        'peak_nm': np.float32(prof['peak_nm']),
        'peak_hm': np.float32(prof['peak_hm']),
        'peak_in': bool(prof['peak_in']),
        'lon': np.asarray(prof['lon'], dtype=np.float32),
        'lat': np.asarray(prof['lat'], dtype=np.float32),
        'h': np.asarray(prof['h'], dtype=np.float32),
        'ne': np.asarray(prof['ne'], dtype=np.float32),
        **iono()._empty_iono(),
        'ext_lon': np.asarray(prof['ext_lon'], dtype=np.float32),
        'ext_lat': np.asarray(prof['ext_lat'], dtype=np.float32),
        'ext_h': np.asarray(prof['ext_h'], dtype=np.float32),
        'ext_ne': np.asarray(prof['ext_ne'], dtype=np.float32),
    }


def _load_day_occultations(day, min_points, cache):
    if day in cache:
        return cache[day]
    try:
        profs, _n = iono().load_occultations(day, min_points)
    except (OSError, ValueError, FileNotFoundError) as exc:
        log(f'  读掩星失败 {day}: {exc}')
        cache[day] = {}
        return cache[day]
    cache[day] = {str(p['name']): p for p in profs}
    return cache[day]


def materialize(rows, meta=None, desc='读样本'):
    meta = meta or {}
    window_min = knob(meta, 'window_min', 30.0)
    top_vtec = knob(meta, 'top_vtec', 2.0)
    min_rays = knob(meta, 'min_rays', 8, int)
    min_points = knob(meta, 'min_points', MIN_POINTS, int)
    by_tec = {}
    for row in rows:
        by_tec.setdefault(row.tec, []).append(row)
    samples = []
    skipped = {'立方': 0, '剖面': 0, 'F10.7': 0, '射线不足': 0}
    occ_cache = {}
    bar = tqdm(
        sorted(by_tec), desc=desc, unit='天', file=sys.stderr,
        ascii=True, dynamic_ncols=True, mininterval=0.5,
    )
    for tec_path in bar:
        group = by_tec[tec_path]
        try:
            day_rays = iono().load_day(tec_path)
            iono().apply_top_day(day_rays, top_vtec)
        except (OSError, ValueError) as exc:
            skipped['立方'] += len(group)
            log(f'  读立方失败 {os.path.basename(tec_path)}: {exc}')
            continue
        for row in group:
            try:
                f107 = _read_f107_value(row.f107)
            except (OSError, ValueError, json.JSONDecodeError):
                f107 = None
            if f107 is None:
                skipped['F10.7'] += 1
                continue
            when = datetime.strptime(row.stem, '%Y%m%d_%H%M%S').replace(tzinfo=timezone.utc)
            rays = iono().rays_from_day(day_rays, when, window_min)
            if int(rays.shape[0]) < min_rays:
                skipped['射线不足'] += 1
                continue
            if _is_cosmic_row(row):
                profs = _load_day_occultations(row.day, min_points, occ_cache)
                prof = profs.get(row.station)
                if prof is None:
                    skipped['剖面'] += 1
                    continue
                samples.append(_make_cosmic_sample(row, rays, prof, f107))
                continue
            prof = load_profile(row.iono, row.lat, row.lon)
            if prof is None:
                skipped['剖面'] += 1
                continue
            samples.append(_make_sample(row, rays, prof, f107))
        del day_rays
    bar.close()
    skipped_n = sum(skipped.values())
    if skipped_n:
        detail = '  '.join(f'{key} {val}' for key, val in skipped.items() if val)
        log(f'{desc} 跳过 {skipped_n}（{detail}）')
    log(f'{desc} {len(samples)} 条')
    return samples


def _month_text(days):
    if not days:
        return ''
    counts = {}
    for day in days:
        counts[day[4:6]] = counts.get(day[4:6], 0) + 1
    return '  '.join(f'{int(month)}月 {counts[month]}' for month in sorted(counts))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='TEC / F10.7 / 真值剖面按天随机 7:2:1')
    p.add_argument('--source', choices=('iono', 'cosmic', 'joint'), default='iono')
    p.add_argument('--tec-dir', default=os.path.join(ROOT, 'Adap', 'TEC'))
    p.add_argument('--output-dir', default=os.path.join(HERE, 'split'))
    p.add_argument(
        '--lock-days', default='',
        help='锁住这份划分里已经分好的 UTC 日。空则不锁。联合默认锁垂测 Split',
    )
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--year', default='2025', help='只收该年的立方。0 表示 prepared 里全部年份')
    p.add_argument('--window-min', type=float, default=30.0)
    p.add_argument('--top-vtec', type=float, default=2.0)
    p.add_argument('--min-rays', type=int, default=8)
    p.add_argument('--min-points', type=int, default=MIN_POINTS, help='掩星立方体内最少切点数')
    p.add_argument('--kp-max', type=float, default=5.0, help='剔除 Kp>=该值的时刻；9.5 相当于不过滤')
    p.add_argument('--f107-span-min', type=int, default=180)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        npz_of = list_npz(args.tec_dir, args.year)
    except RuntimeError as exc:
        log(str(exc))
        return 1
    if not npz_of:
        log(f'没有 {args.year} 年的预处理射线')
        return 1
    log(f'源 {args.source}  立方 {len(npz_of)} 天  {min(npz_of)} .. {max(npz_of)}')
    pairs, skipped, per_station, n_file = find_pairs(
        args.source, npz_of, args.window_min, args.top_vtec, args.min_rays,
        args.kp_max, args.f107_span_min, args.min_points,
    )
    skip_n = sum(skipped.values())
    if skip_n:
        log('跳过 ' + '  '.join(f'{key} {val}' for key, val in skipped.items()))
    if n_file:
        log(f'掩星文件 {n_file}')
    if per_station:
        log('样本 ' + '  '.join(f'{name} {per_station[name]}' for name in sorted(per_station)))
    if not pairs:
        log('没有同时具备射线、F10.7 和剖面的时刻')
        return 1
    out = os.path.abspath(args.output_dir)
    lock_dir = args.lock_days.strip()
    if not lock_dir and args.source == 'joint':
        lock_dir = IONO_SPLIT
    if lock_dir:
        log(f'日期锁在 {lock_dir}')
    buckets, n_known, n_fresh = assign_days(pairs, out, args.seed, lock_dir or None)
    meta = {
        'unit': 'day',
        'source': args.source,
        'ratios': '7:2:1',
        'by_month': '1',
        'seed': str(int(args.seed)),
        'year': str(args.year),
        'lock_days': '1' if lock_dir else '0',
        'window_min': _num_text(args.window_min),
        'top_vtec': _num_text(args.top_vtec),
        'min_rays': str(int(args.min_rays)),
        'min_points': str(int(args.min_points)),
        'kp_max': _num_text(args.kp_max),
        'f107_span_min': str(int(args.f107_span_min)),
    }
    for name in SPLIT_NAMES:
        write_list(os.path.join(out, f'{name}.txt'), buckets[name], meta)
    kept = [row for name in SPLIT_NAMES for row in buckets[name]]
    n_days = len({row.day for row in kept})
    if lock_dir:
        log(f'纳入 {n_days} 天、{len(kept)} 条  锁垂测日期 {n_known} 天')
    elif n_known:
        log(f'纳入 {n_days} 天、{len(kept)} 条  已有 {n_known} 天保持原集合  新 {n_fresh} 天按月 7:2:1')
    else:
        log(f'纳入 {n_days} 天、{len(kept)} 条  按月 7:2:1  seed={args.seed}')
    for name in SPLIT_NAMES:
        rows = buckets[name]
        days = sorted({row.day for row in rows})
        months = _month_text(days)
        extra = f'  （{months}）' if months else ''
        log(f'{name:<5} {len(days)} 天  {len(rows)} 条{extra}')
        log(f'       -> {os.path.join(out, name + ".txt")}')
    if not buckets['train']:
        log('警告: train 为空')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
