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
import io
import json
import re
import tarfile
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
from scipy.io import loadmat, netcdf_file
from tqdm.auto import tqdm

from grid import (
    HEIGHT_MAX_KM,
    HEIGHT_MIN_KM,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    N_HEIGHT,
    N_NODES,
    latlon2raz,
    lonlat_to_xy,
    xy_to_lonlat,
)
from sim import autocast_ctx, resolve_amp, timestamp_to_time


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


DT_SEC = 30
MAT_VARS = ('Stations', 'PrnIndex', 'AziMats', 'ElevMats', 'LatMats', 'LonMats', 'STEC')


def date_from_mat_name(path):
    m = re.search(r'(\d{8})', os.path.basename(path))
    if not m:
        raise ValueError(f'文件名里没有 YYYYMMDD: {path}')
    return datetime.strptime(m.group(1), '%Y%m%d').replace(tzinfo=timezone.utc)


def station_ids(lon, lat):
    ids = []
    k = 0
    for i, (lo, la) in enumerate(zip(lon, lat)):
        if (LON_MIN <= lo <= LON_MAX) and (LAT_MIN <= la <= LAT_MAX):
            k += 1
            ids.append(f'STA{k:02d}')
        else:
            ids.append(f'S{i:03d}')
    return ids


def sat_ids_from_prn(mat):
    prn = mat['PrnIndex'][0, 0]
    gps = np.asarray(prn['GPS']).ravel()
    glo = np.asarray(prn['GLO']).ravel()
    ids = [f'G{int(v):02d}' for v in gps]
    if glo.size and np.all(glo >= 33):
        ids += [f'R{int(v) - 32:02d}' for v in glo]
    else:
        ids += [f'R{int(v):02d}' for v in glo]
    return ids


def circ_abs_diff(a, b):
    d = np.mod(np.asarray(a) - np.asarray(b) + 180.0, 360.0) - 180.0
    return np.abs(d)


def in_cube_xy(lon, lat):
    return (
        (lon >= LON_MIN) & (lon <= LON_MAX)
        & (lat >= LAT_MIN) & (lat <= LAT_MAX)
    )


def pierce_by_angles(sta_lon, sta_lat, az_deg, el_deg, height_km):
    xs, ys = lonlat_to_xy(sta_lon, sta_lat)
    el_rad = np.radians(el_deg)
    az_rad = np.radians(az_deg)
    horiz_km = height_km / np.tan(el_rad)
    x = xs + horiz_km * np.sin(az_rad)
    y = ys + horiz_km * np.cos(az_rad)
    lon, lat = xy_to_lonlat(x, y)
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)

FOF2_SCALE = 1.0 / 1.24e10
CM3_TO_M3 = 1.0e6
SAO_MISSING = 9999.0


SAO_WIDTH = {
    1: 7, 2: 120, 3: 1, 4: 8, 5: 2, 6: 7,
    7: 8, 8: 8, 9: 3, 10: 1, 11: 8,
    12: 8, 13: 8, 14: 3, 15: 1, 16: 8,
    17: 8, 18: 8, 19: 3, 20: 1, 21: 8,
    22: 8, 23: 3, 24: 1, 25: 8,
    26: 8, 27: 3, 28: 1, 29: 8,
    30: 8, 31: 3, 32: 1, 33: 8,
    34: 3, 35: 3, 36: 3,
    37: 11, 38: 11, 39: 11, 40: 20,
    41: 1, 42: 11,
    43: 8, 44: 3, 45: 1, 46: 8,
    47: 8, 48: 3, 49: 1, 50: 8,
    51: 8, 52: 8, 53: 8,
    54: 1, 55: 1, 56: 1,
}


def peak_nm_hm(ne, height):
    col = np.asarray(ne, dtype=np.float64)
    h = np.asarray(height, dtype=np.float64)
    ok = np.isfinite(col) & (col > 0) & np.isfinite(h)
    if not np.any(ok):
        return float('nan'), float('nan')
    k = int(np.argmax(np.where(ok, col, -np.inf)))
    return float(col[k]), float(h[k])


def nmf2_to_fof2(nmf2):
    if not np.isfinite(nmf2) or nmf2 <= 0:
        return float('nan')
    return float(np.sqrt(nmf2 * FOF2_SCALE))


def _sao_index(text):
    counts = []
    for line in text.splitlines()[:2]:
        line = line.ljust(120)
        for i in range(0, 120, 3):
            tok = line[i:i + 3].strip()
            counts.append(int(tok) if tok else 0)
    if len(counts) != 80:
        raise ValueError(f'SAO 索引长度 {len(counts)}')
    return counts


def _take_numbers(blob, width, count):
    vals = []
    for i in range(count):
        tok = blob[i * width:(i + 1) * width].strip()
        if not tok:
            vals.append(float('nan'))
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            vals.append(float('nan'))
    return np.asarray(vals, dtype=np.float64)


def _sao_body(lines, counts):
    body_lines = list(lines[2:])
    n1 = int(counts[0]) * SAO_WIDTH[1]
    if n1 > 0 and body_lines and len(body_lines[0]) < n1:
        body_lines[0] = body_lines[0].ljust(n1)
    acc = 0
    start2 = 0
    while start2 < len(body_lines) and acc < n1:
        acc += len(body_lines[start2])
        start2 += 1
    n2 = int(counts[1])
    if n2 > 0 and acc == n1:
        end2 = min(start2 + n2, len(body_lines))
        for j in range(start2, end2):
            if len(body_lines[j]) < 120:
                body_lines[j] = body_lines[j].ljust(120)
    return ''.join(body_lines)


def parse_sao(path):
    text = open(path, 'r', encoding='ascii', errors='replace').read().replace('\r\n', '\n').replace('\r', '\n')
    lines = text.split('\n')
    counts = _sao_index(text)
    body = _sao_body(lines, counts)
    pos = 0
    groups = {}
    for g in range(1, 54):
        n = counts[g - 1]
        width = SAO_WIDTH[g]
        nbytes = n * width
        chunk = body[pos:pos + nbytes]
        pos += nbytes
        if n and g in (4, 51, 52, 53):
            groups[g] = _take_numbers(chunk, width, n)
    if 51 not in groups:
        raise ValueError('SAO 没有真高剖面')
    h = groups[51]
    if 53 in groups:
        ne_cm3 = groups[53]
        n = min(h.size, ne_cm3.size)
        h = h[:n]
        ne = ne_cm3[:n] * CM3_TO_M3
    elif 52 in groups:
        fp = groups[52]
        n = min(h.size, fp.size)
        h = h[:n]
        ne = (fp[:n] ** 2) / FOF2_SCALE
    else:
        raise ValueError('SAO 没有真高剖面')
    ok = np.isfinite(h) & np.isfinite(ne) & (h > 0) & (h < SAO_MISSING) & (ne > 0)
    h = h[ok]
    ne = ne[ok]
    if h.size < 5:
        raise ValueError('SAO 剖面点太少')
    order = np.argsort(h)
    h = h[order]
    ne = ne[order]
    keep = np.ones(h.size, dtype=bool)
    for i in range(1, h.size):
        if abs(h[i] - h[i - 1]) < 1e-3:
            if ne[i] >= ne[i - 1]:
                keep[i - 1] = False
            else:
                keep[i] = False
    h = h[keep]
    ne = ne[keep]
    chars = groups.get(4, np.array([]))
    fo = float(chars[0]) if chars.size >= 1 else float('nan')
    hm = float(chars[31]) if chars.size >= 32 else float('nan')
    if not np.isfinite(fo) or fo >= SAO_MISSING:
        fo = nmf2_to_fof2(float(np.max(ne)))
    if not np.isfinite(hm) or hm >= SAO_MISSING:
        _nm, hm = peak_nm_hm(ne, h)
    return h, ne, hm, fo

FOF2_PER_M3 = 1.0 / 1.24e10
COSMIC_ROOT = os.path.join(ROOT, 'COSMIC2', 'Orin_Data')
CM3_TO_M3 = 1.0e6
MISSING = -999.0
MIN_ELEV = 10.0
AZ_MAX_DEG = 1.0
NEG_RUN_KM = 30.0
TOP_G = 0.125
TOP_R = 100.0
TOP_THICK_DEFAULT = 50.0
KIND_COSMIC = 0
KIND_IONO = 1


def cosmic_tar(day):
    year = day[:4]
    doy = datetime.strptime(day, '%Y%m%d').timetuple().tm_yday
    return os.path.join(COSMIC_ROOT, year, f'{doy:03d}', f'ionPrf_prov1_{year}_{doy:03d}.tar.gz')


def _attr(ds, key, default=float('nan')):
    raw = ds._attributes.get(key, None) if hasattr(ds, '_attributes') else None
    if raw is None:
        raw = getattr(ds, key, default)
    try:
        return float(np.asarray(raw).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return float('nan')


def _keep_positive(h, ne_cm3, inside):
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return None
    order = idx[np.argsort(h[idx])]
    ne = ne_cm3[order]
    hh = h[order]
    keep_local = np.ones(order.size, dtype=bool)
    i = 0
    n = int(order.size)
    while i < n:
        if ne[i] >= 0.0:
            i += 1
            continue
        j = i + 1
        while j < n and ne[j] < 0.0:
            j += 1
        if float(hh[j - 1] - hh[i]) >= NEG_RUN_KM:
            return None
        keep_local[i:j] = False
        i = j
    keep_local &= ne > 0.0
    keep = np.zeros(h.shape, dtype=bool)
    keep[order[keep_local]] = True
    return keep


def _topside_ne(h_km, hm, nm, thick):
    h_km = np.atleast_1d(np.asarray(h_km, dtype=np.float64))
    dh = h_km - hm
    delta = TOP_G * dh
    z = dh / (thick * (1.0 + (TOP_R * delta) / (TOP_R * thick + delta)))
    out = np.empty(h_km.shape, dtype=np.float64)
    big = z > 40.0
    out[big] = nm * 4.0 * np.exp(-z[big])
    e = np.exp(z[~big])
    out[~big] = nm * 4.0 * e / (1.0 + e) ** 2
    return out


def _fit_top_thickness(h, ne, hm, nm):
    above = np.flatnonzero((h > hm + 40.0) & (ne > 0.0) & (ne < 0.9 * nm))
    if above.size == 0 or not np.isfinite(nm) or nm <= 0.0:
        return TOP_THICK_DEFAULT
    i = int(above[np.argmax(h[above])])
    target = float(ne[i])
    href = float(h[i])
    lo, hi = 5.0, 400.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        est = float(_topside_ne(href, hm, nm, mid)[0])
        if est > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _empty_ext():
    z = np.zeros(0, dtype=np.float32)
    return {'ext_lon': z, 'ext_lat': z, 'ext_h': z, 'ext_ne': z}


def extend_cosmic(lon, lat, h, ne, peak_hm, peak_nm):
    if h.size == 0:
        return _empty_ext()
    k = int(np.argmax(h))
    h_top = float(h[k])
    ne_top = float(ne[k])
    hm = float(peak_hm)
    nm = float(peak_nm)
    if (
        ne_top <= 0.0 or not np.isfinite(hm) or not np.isfinite(nm) or nm <= 0.0
        or hm > h_top + 10.0
        or h_top >= HEIGHT_MAX_KM - 20.0
    ):
        return _empty_ext()
    thick = _fit_top_thickness(np.asarray(h, dtype=np.float64), np.asarray(ne, dtype=np.float64), hm, nm)
    model_h = np.linspace(HEIGHT_MIN_KM, HEIGHT_MAX_KM, N_HEIGHT)
    sel = model_h[model_h > h_top]
    if sel.size < 4:
        return _empty_ext()
    base = float(_topside_ne(h_top, hm, nm, thick)[0])
    if not np.isfinite(base) or base <= 0.0:
        return _empty_ext()
    ext = ne_top * _topside_ne(sel, hm, nm, thick) / base
    if not np.all(np.isfinite(ext)) or float(ext[0]) > ne_top * 1.001 or float(ext[-1]) > float(ext[0]):
        return _empty_ext()
    n = int(sel.size)
    return {
        'ext_lon': np.full(n, float(lon[k]), dtype=np.float32),
        'ext_lat': np.full(n, float(lat[k]), dtype=np.float32),
        'ext_h': sel.astype(np.float32),
        'ext_ne': ext.astype(np.float32),
    }


def read_profile(raw, min_points):
    ds = netcdf_file(io.BytesIO(raw), mmap=False)
    try:
        h = np.asarray(ds.variables['MSL_alt'].data, dtype=np.float64)
        lat = np.asarray(ds.variables['GEO_lat'].data, dtype=np.float64)
        lon = np.asarray(ds.variables['GEO_lon'].data, dtype=np.float64)
        ne_cm3 = np.asarray(ds.variables['ELEC_dens'].data, dtype=np.float64)
        missing = np.abs(ne_cm3 - MISSING) <= 1.0
        inside = (
            (lon >= LON_MIN) & (lon <= LON_MAX)
            & (lat >= LAT_MIN) & (lat <= LAT_MAX)
            & (h >= HEIGHT_MIN_KM) & (h <= HEIGHT_MAX_KM)
            & np.isfinite(lon) & np.isfinite(lat) & np.isfinite(h) & np.isfinite(ne_cm3)
            & ~missing
        )
        keep = _keep_positive(h, ne_cm3, inside)
        if keep is None or int(keep.sum()) < min_points:
            return None
        ne_m3 = ne_cm3[keep] * CM3_TO_M3
        k = int(np.argmax(ne_m3))
        peak_lon = float(lon[keep][k])
        peak_lat = float(lat[keep][k])
        peak_nm = float(ne_m3[k])
        peak_hm = float(h[keep][k])
        ed_lon = _attr(ds, 'edmaxlon')
        ed_lat = _attr(ds, 'edmaxlat')
        ed_alt = _attr(ds, 'edmaxalt')
        ed_nm = _attr(ds, 'edmax') * CM3_TO_M3
        peak_in = (
            np.isfinite(ed_lon) and np.isfinite(ed_lat) and np.isfinite(ed_alt) and np.isfinite(ed_nm)
            and ed_nm > 0.0
            and LON_MIN <= ed_lon <= LON_MAX and LAT_MIN <= ed_lat <= LAT_MAX
            and HEIGHT_MIN_KM <= ed_alt <= HEIGHT_MAX_KM
        )
        if peak_in:
            peak_lon, peak_lat = float(ed_lon), float(ed_lat)
            peak_nm, peak_hm = float(ed_nm), float(ed_alt)

        ext_hm = float(ed_alt) if np.isfinite(ed_alt) and ed_alt > 0.0 else peak_hm
        ext_nm = float(ed_nm) if np.isfinite(ed_nm) and ed_nm > 0.0 else peak_nm
        year = int(_attr(ds, 'year'))
        month = int(_attr(ds, 'month'))
        day = int(_attr(ds, 'day'))
        hour = int(_attr(ds, 'hour'))
        minute = int(_attr(ds, 'minute'))
        second = float(_attr(ds, 'second', 0.0))
        if not np.isfinite(second):
            second = 0.0
        when = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        when += timedelta(seconds=second)
        lon_k = lon[keep].astype(np.float32)
        lat_k = lat[keep].astype(np.float32)
        h_k = h[keep].astype(np.float32)
        ne_k = ne_m3.astype(np.float32)
        return {
            'when': when,
            'lon': lon_k,
            'lat': lat_k,
            'h': h_k,
            'ne': ne_k,
            **extend_cosmic(lon_k, lat_k, h_k, ne_k, ext_hm, ext_nm),
            'peak_lon': np.float32(peak_lon),
            'peak_lat': np.float32(peak_lat),
            'peak_nm': np.float32(peak_nm),
            'peak_hm': np.float32(peak_hm),
            'peak_in': bool(peak_in),
        }
    finally:
        ds.close()


def load_occultations(day, min_points):
    path = cosmic_tar(day)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    kept = []
    n_file = 0
    total = os.path.getsize(path)
    with tarfile.open(path, 'r:gz') as tf:
        raw_file = getattr(tf.fileobj, 'fileobj', None)
        bar = tqdm(
            total=total if raw_file is not None else None,
            desc=f'{day} 掩星',
            unit='B',
            unit_scale=True,
            file=sys.stderr,
            ascii=True,
            dynamic_ncols=False,
            ncols=108,
            mininterval=0.5,
            leave=False,
        )
        last = 0
        try:
            for member in tf:
                if raw_file is not None:
                    pos = raw_file.tell()
                    if pos > last:
                        bar.update(min(pos - last, max(0, total - bar.n)))
                        last = pos
                if not member.isfile():
                    continue
                n_file += 1
                raw = tf.extractfile(member).read()
                try:
                    prof = read_profile(raw, min_points)
                except (ValueError, OSError, KeyError):
                    continue
                if prof is not None:
                    prof['name'] = os.path.basename(member.name)
                    kept.append(prof)
        finally:
            if raw_file is not None and bar.n < total:
                bar.update(total - bar.n)
            bar.close()
    return kept, n_file


def open_tec(path):
    mat = loadmat(path, variable_names=list(MAT_VARS))
    sta_lat = mat['Stations']['Lat'][0, 0].ravel().astype(np.float64)
    sta_lon = mat['Stations']['Lon'][0, 0].ravel().astype(np.float64)
    stec = np.asarray(mat['STEC'], dtype=np.float64)
    sat_id = sat_ids_from_prn(mat)
    n_sat = int(stec.shape[1])
    if len(sat_id) < n_sat:
        sat_id = sat_id + [f'SAT{i + 1:02d}' for i in range(len(sat_id), n_sat)]
    return {
        'sta_lat': sta_lat[None, :],
        'sta_lon': sta_lon[None, :],
        'sid': station_ids(sta_lon, sta_lat),
        'sat_id': sat_id,
        'azi': np.asarray(mat['AziMats'], dtype=np.float64),
        'elev': np.asarray(mat['ElevMats'], dtype=np.float64),
        'ipp_lat': np.asarray(mat['LatMats'], dtype=np.float64),
        'ipp_lon': np.asarray(mat['LonMats'], dtype=np.float64),
        'stec': stec,
        'n_t': int(stec.shape[0]),
    }


def _apply_top_vec(raw, x0, y0, x1, y1, z1, top_vtec):
    if top_vtec <= 0.0:
        return raw
    dist = np.hypot(np.hypot(x1 - x0, y1 - y0), z1)
    sin_el = np.where(dist > 0.0, z1 / dist, 0.15)
    sin_el = np.maximum(sin_el, 0.15)
    return np.maximum(raw - top_vtec / sin_el, 0.2 * raw)


def _chunk_kept(pack, i0, i1):
    az = pack['azi'][i0:i1]
    el = pack['elev'][i0:i1]
    ipp_lat = pack['ipp_lat'][i0:i1]
    ipp_lon = pack['ipp_lon'][i0:i1]
    stec = pack['stec'][i0:i1]
    el_use = np.where(el >= MIN_ELEV, el, np.nan)
    finite = (
        np.isfinite(az) & np.isfinite(el_use) & np.isfinite(stec)
        & np.isfinite(ipp_lat) & np.isfinite(ipp_lon)
        & (stec > 0.0)
    )
    if not np.any(finite):
        return None
    lon90, lat90 = pierce_by_angles(
        pack['sta_lon'], pack['sta_lat'], az, el_use, HEIGHT_MIN_KM,
    )
    lon1000, lat1000 = pierce_by_angles(
        pack['sta_lon'], pack['sta_lat'], az, el_use, HEIGHT_MAX_KM,
    )
    _, az_ipp = latlon2raz(ipp_lat, ipp_lon, pack['sta_lat'], pack['sta_lon'])
    keep = (
        finite
        & (circ_abs_diff(az, az_ipp) <= AZ_MAX_DEG)
        & in_cube_xy(ipp_lon, ipp_lat)
        & in_cube_xy(lon90, lat90)
        & in_cube_xy(lon1000, lat1000)
    )
    tt, si, sj = np.nonzero(keep)
    if tt.size == 0:
        return None
    x0, y0 = lonlat_to_xy(lon90[tt, si, sj], lat90[tt, si, sj])
    x1, y1 = lonlat_to_xy(lon1000[tt, si, sj], lat1000[tt, si, sj])
    return tt, si, sj, x0, y0, x1, y1, stec[tt, si, sj]


def rays_from_day(day, when, window_min):
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    day_start = when.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    sec = (when.astimezone(timezone.utc) - day_start).total_seconds()
    half = float(window_min) * 60.0 / 2.0
    i0 = max(0, int(np.floor((sec - half) / DT_SEC)))
    i1 = min(day['n_t'], int(np.ceil((sec + half) / DT_SEC)))
    keys = []
    dts = []
    its = []
    rows = []
    n_sat = int(day['n_sat'])
    for it in range(i0, i1):
        n = int(day['sat'][it].size)
        if n == 0:
            continue
        keys.append(day['sta'][it].astype(np.int64) * n_sat + day['sat'][it].astype(np.int64))
        dts.append(np.full(n, it * DT_SEC - sec, dtype=np.float64))
        its.append(np.full(n, it, dtype=np.int32))
        rows.append(day['feat'][it])
    if not keys:
        return np.zeros((0, 9), dtype=np.float32)
    key = np.concatenate(keys)
    dt = np.concatenate(dts)
    it = np.concatenate(its)
    feat = np.concatenate(rows, axis=0)
    order = np.lexsort((it, np.abs(dt), key))
    key_s = key[order]
    first = np.empty(key_s.size, dtype=bool)
    first[0] = True
    first[1:] = key_s[1:] != key_s[:-1]
    chosen = order[first]
    sta = (key[chosen] // n_sat).astype(np.int64)
    sat = (key[chosen] % n_sat).astype(np.int64)
    sid = day['sid']
    sat_id = day['sat_id']
    rank = sorted(range(chosen.size), key=lambda i: (sid[int(sta[i])], sat_id[int(sat[i])]))
    return np.ascontiguousarray(feat[chosen][rank])


def apply_top_day(day, top_vtec):
    if top_vtec <= 0.0:
        return
    z1 = float(HEIGHT_MAX_KM - HEIGHT_MIN_KM)
    for feat in day['feat']:
        if feat.size == 0:
            continue
        feat[:, 8] = _apply_top_vec(
            feat[:, 8], feat[:, 0], feat[:, 1], feat[:, 3], feat[:, 4], z1, top_vtec,
        ).astype(np.float32)


def _empty_iono():
    z = np.zeros(0, dtype=np.float32)
    return {'iono_lon': z, 'iono_lat': z, 'iono_h': z, 'iono_ne': z}


def _empty_profile():
    z = np.zeros(0, dtype=np.float32)
    return {'lon': z, 'lat': z.copy(), 'h': z.copy(), 'ne': z.copy()}


def sample_volume(vol, lon, lat, h):
    nx = N_NODES - 1
    nz = N_HEIGHT - 1
    x = ((lon - LON_MIN) / (LON_MAX - LON_MIN) * nx).clamp(0, nx)
    y = ((lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * nx).clamp(0, nx)
    z = ((h - HEIGHT_MIN_KM) / (HEIGHT_MAX_KM - HEIGHT_MIN_KM) * nz).clamp(0, nz)
    x0 = x.floor().long()
    y0 = y.floor().long()
    z0 = z.floor().long()
    x1 = (x0 + 1).clamp(max=nx)
    y1 = (y0 + 1).clamp(max=nx)
    z1 = (z0 + 1).clamp(max=nz)
    xd = (x - x0.float())
    yd = (y - y0.float())
    zd = (z - z0.float())

    def corner(ix, iy, iz):
        return vol[ix, iy, iz]

    c00 = corner(x0, y0, z0) * (1.0 - xd) + corner(x1, y0, z0) * xd
    c01 = corner(x0, y0, z1) * (1.0 - xd) + corner(x1, y0, z1) * xd
    c10 = corner(x0, y1, z0) * (1.0 - xd) + corner(x1, y1, z0) * xd
    c11 = corner(x0, y1, z1) * (1.0 - xd) + corner(x1, y1, z1) * xd
    c0 = c00 * (1.0 - yd) + c10 * yd
    c1 = c01 * (1.0 - yd) + c11 * yd
    return c0 * (1.0 - zd) + c1 * zd

TEC_DIR = os.path.join(ROOT, 'Adap', 'TEC')
OUT_DIR = os.path.join(TEC_DIR, 'prepared')
N_EPOCH = 2880
STEC_MAX = 500.0
NC_CHUNK = 2_000_000
_NC_NAME = re.compile(r'^STEC_(\d{4})(\d{3})\.nc$', re.IGNORECASE)




def _feat(x0, y0, x1, y1, stec):
    z1 = float(HEIGHT_MAX_KM - HEIGHT_MIN_KM)
    dx = np.asarray(x1, dtype=np.float64) - np.asarray(x0, dtype=np.float64)
    dy = np.asarray(y1, dtype=np.float64) - np.asarray(y0, dtype=np.float64)
    horiz = np.hypot(dx, dy)
    n = dx.shape[0]
    return np.column_stack([
        x0, y0, np.zeros(n, dtype=np.float64), x1, y1, np.full(n, z1),
        np.arctan2(dx, dy), np.arctan2(horiz, z1), stec,
    ]).astype(np.float32)


def _unique_rows(epoch, sat, sta, feat):
    if epoch.size == 0:
        return epoch, sat, sta, feat
    order = np.lexsort((sat, sta, epoch))
    epoch = epoch[order]
    sat = sat[order]
    sta = sta[order]
    feat = feat[order]
    if epoch.size == 1:
        return epoch, sat, sta, feat
    same = (
        (epoch[1:] == epoch[:-1])
        & (sat[1:] == sat[:-1])
        & (sta[1:] == sta[:-1])
    )
    keep = np.empty(epoch.size, dtype=bool)
    keep[0] = True
    keep[1:] = ~same
    return epoch[keep], sat[keep], sta[keep], feat[keep]


def _write_day(path, n_t, epoch, sat, sta, feat, sid, sat_id, source):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez(
        tmp,
        n_t=np.int32(n_t),
        epoch=np.asarray(epoch, dtype=np.int16),
        sat=np.asarray(sat, dtype=np.int16),
        sta=np.asarray(sta, dtype=np.int16),
        feat=np.asarray(feat, dtype=np.float32).reshape(-1, 9),
        sid=np.asarray(list(sid), dtype='U32'),
        sat_id=np.asarray(list(sat_id), dtype='U16'),
        source=np.asarray(source),
    )
    os.replace(tmp, path)


def load_day(path):
    with np.load(path) as z:
        n_t = int(z['n_t'])
        epoch = np.asarray(z['epoch'], dtype=np.int32)
        sat = np.asarray(z['sat'], dtype=np.int32)
        sta = np.asarray(z['sta'], dtype=np.int32)
        feat = np.array(z['feat'], dtype=np.float32, copy=True)
        sid = [str(x) for x in np.atleast_1d(z['sid'])]
        sat_id = [str(x) for x in np.atleast_1d(z['sat_id'])]
    sat_bins = [np.zeros(0, dtype=np.int32) for _ in range(n_t)]
    sta_bins = [np.zeros(0, dtype=np.int32) for _ in range(n_t)]
    feat_bins = [np.zeros((0, 9), dtype=np.float32) for _ in range(n_t)]
    if epoch.size:
        if int(epoch.min()) < 0 or int(epoch.max()) >= n_t:
            raise ValueError(f'历元超出 0..{n_t - 1}: {path}')
        change = np.flatnonzero(np.diff(epoch)) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [epoch.size]))
        for a, b in zip(starts, ends):
            it = int(epoch[a])
            sat_bins[it] = np.ascontiguousarray(sat[a:b], dtype=np.int32)
            sta_bins[it] = np.ascontiguousarray(sta[a:b], dtype=np.int32)
            feat_bins[it] = np.ascontiguousarray(feat[a:b], dtype=np.float32)
    return {
        'n_t': n_t,
        'n_sat': len(sat_id),
        'sid': sid,
        'sat_id': sat_id,
        'sat': sat_bins,
        'sta': sta_bins,
        'feat': feat_bins,
    }


def _codes(raw):
    text = np.asarray(raw)
    u8 = np.ascontiguousarray(text).view(np.uint8).reshape(text.shape[0], -1)
    buf = np.zeros((u8.shape[0], 4), dtype=np.uint8)
    buf[:, :min(4, u8.shape[1])] = u8[:, :4]
    return np.ascontiguousarray(buf).view(np.uint32).ravel().copy()


def _decode(code):
    raw = np.array([int(code)], dtype=np.uint32).view(np.uint8).tobytes()
    return raw.decode('ascii', 'replace').replace('\x00', '').strip()


def _ecef_to_latlon(xyz):
    a = 6378137.0
    b = a * (1.0 - 1.0 / 298.257223563)
    e2 = 1.0 - (b * b) / (a * a)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    lon = np.degrees(np.arctan2(y, x))
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - e2))
    for _ in range(8):
        n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + e2 * n * np.sin(lat), p)
    return np.degrees(lat), lon


def _scaled(raw, scale, offset, fill):
    out = raw.astype(np.float64) * float(scale) + float(offset)
    return np.where(raw == fill, np.nan, out)


def _var_scale(ds):
    scale = float(np.asarray(ds.attrs.get('scale_factor', 1.0)).reshape(-1)[0])
    offset = float(np.asarray(ds.attrs.get('add_offset', 0.0)).reshape(-1)[0])
    fill = int(np.asarray(ds.attrs.get('_FillValue', -32768)).reshape(-1)[0])
    return scale, offset, fill


def _nc_date(path):
    matched = _NC_NAME.match(os.path.basename(path))
    if not matched:
        raise ValueError(f'nc 文件名不是 STEC_YYYYDDD.nc: {path}')
    year = int(matched.group(1))
    doy = int(matched.group(2))
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1)


def process_mat(path, out_path, stec_max):
    pack = open_tec(path)
    stec = np.array(pack['stec'], dtype=np.float64, copy=True)
    n_hi = int(np.sum(np.isfinite(stec) & (stec > stec_max)))
    pack['stec'] = np.where(
        np.isfinite(stec) & (stec > 0.0) & (stec <= stec_max), stec, np.nan,
    )
    n_t = int(pack['n_t'])
    epochs, sats, stas, feats = [], [], [], []
    chunk = 64
    for i0 in range(0, n_t, chunk):
        got = _chunk_kept(pack, i0, min(n_t, i0 + chunk))
        if got is None:
            continue
        tt, si, sj, x0, y0, x1, y1, tec = got
        epochs.append(tt.astype(np.int32) + i0)
        sats.append(si.astype(np.int32))
        stas.append(sj.astype(np.int32))
        feats.append(_feat(x0, y0, x1, y1, tec))
    if epochs:
        epoch = np.concatenate(epochs)
        sat = np.concatenate(sats)
        sta = np.concatenate(stas)
        feat = np.concatenate(feats, axis=0)
    else:
        epoch = np.zeros(0, dtype=np.int32)
        sat = np.zeros(0, dtype=np.int32)
        sta = np.zeros(0, dtype=np.int32)
        feat = np.zeros((0, 9), dtype=np.float32)
    n_before = int(epoch.size)
    epoch, sat, sta, feat = _unique_rows(epoch, sat, sta, feat)
    _write_day(
        out_path, n_t, epoch, sat, sta, feat, pack['sid'], pack['sat_id'], 'mat',
    )
    log(
        f'{os.path.basename(path)}  mat  射线 {epoch.size}  '
        f'重复去掉 {n_before - epoch.size}  STEC>{stec_max:g} 丢掉 {n_hi}  '
        f'-> {os.path.basename(out_path)}'
    )


def process_nc(path, out_path, stec_max):
    import h5py

    when = _nc_date(path)
    midnight = when.timestamp()
    min_elev = float(MIN_ELEV)
    az_max = float(AZ_MAX_DEG)
    epochs, sats, stas, feats = [], [], [], []
    n_hi = 0
    n_raw = 0
    with h5py.File(path, 'r') as f:
        start = float(f['StartTime'][0])
        recv_code = _codes(f['ReceiverName'][:])
        order = np.argsort(recv_code, kind='mergesort')
        sorted_code = recv_code[order]
        first = np.empty(sorted_code.size, dtype=bool)
        first[0] = True
        first[1:] = sorted_code[1:] != sorted_code[:-1]
        uniq = sorted_code[first]
        uniq_row = order[first]
        lat_u, lon_u = _ecef_to_latlon(f['ReceiverECEF'][:][uniq_row].astype(np.float64))
        az_scale, az_off, fill_az = _var_scale(f['Azimuth'])
        el_scale, el_off, fill_el = _var_scale(f['Elevation'])
        lat_scale, lat_off, fill_lat = _var_scale(f['IPPLat'])
        lon_scale, lon_off, fill_lon = _var_scale(f['IPPLon'])
        n = int(f['STEC'].shape[0])
        n_raw = n
        for i0 in range(0, n, NC_CHUNK):
            i1 = min(n, i0 + NC_CHUNK)
            stec = f['STEC'][i0:i1].astype(np.float64, copy=False)
            finite_s = np.isfinite(stec)
            n_hi += int(np.sum(finite_s & (stec > stec_max)))
            el = _scaled(f['Elevation'][i0:i1], el_scale, el_off, fill_el)
            basic = finite_s & (stec > 0.0) & (stec <= stec_max) & (el >= min_elev)
            if not np.any(basic):
                continue
            ipp_lat = _scaled(f['IPPLat'][i0:i1], lat_scale, lat_off, fill_lat)
            ipp_lon = _scaled(f['IPPLon'][i0:i1], lon_scale, lon_off, fill_lon)
            basic &= np.isfinite(ipp_lat) & np.isfinite(ipp_lon) & in_cube_xy(ipp_lon, ipp_lat)
            if not np.any(basic):
                continue
            t_utc = f['Time'][i0:i1].astype(np.float64, copy=False) + (start - midnight)
            epoch = np.rint(t_utc / DT_SEC).astype(np.int32)
            basic &= (epoch >= 0) & (epoch < N_EPOCH) & (np.abs(t_utc - epoch * DT_SEC) <= 15.0)
            if not np.any(basic):
                continue
            rec = _codes(f['RecName'][i0:i1])
            pos = np.searchsorted(uniq, rec)
            known = pos < uniq.size
            known[known] = uniq[pos[known]] == rec[known]
            basic &= known
            idx = np.flatnonzero(basic)
            if idx.size == 0:
                continue
            az = _scaled(f['Azimuth'][i0:i1], az_scale, az_off, fill_az)[idx]
            el_k = el[idx]
            good_ang = np.isfinite(az) & np.isfinite(el_k)
            if not np.any(good_ang):
                continue
            idx = idx[good_ang]
            az = az[good_ang]
            el_k = el_k[good_ang]
            sta_lat = lat_u[pos[idx]]
            sta_lon = lon_u[pos[idx]]
            ipp_lat_k = ipp_lat[idx]
            ipp_lon_k = ipp_lon[idx]
            lon90, lat90 = pierce_by_angles(sta_lon, sta_lat, az, el_k, HEIGHT_MIN_KM)
            lon1000, lat1000 = pierce_by_angles(sta_lon, sta_lat, az, el_k, HEIGHT_MAX_KM)
            _, az_ipp = latlon2raz(ipp_lat_k, ipp_lon_k, sta_lat, sta_lon)
            keep = (
                (circ_abs_diff(az, az_ipp) <= az_max)
                & in_cube_xy(lon90, lat90)
                & in_cube_xy(lon1000, lat1000)
            )
            if not np.any(keep):
                continue
            idx = idx[keep]
            x0, y0 = lonlat_to_xy(lon90[keep], lat90[keep])
            x1, y1 = lonlat_to_xy(lon1000[keep], lat1000[keep])
            sat_code = _codes(f['SatName'][i0:i1])[idx]
            sta_code = rec[idx]
            epochs.append(epoch[idx])
            sats.append(sat_code)
            stas.append(sta_code)
            feats.append(_feat(x0, y0, x1, y1, stec[idx]))
    if epochs:
        epoch = np.concatenate(epochs)
        sat_code = np.concatenate(sats)
        sta_code = np.concatenate(stas)
        feat = np.concatenate(feats, axis=0)
    else:
        epoch = np.zeros(0, dtype=np.int32)
        sat_code = np.zeros(0, dtype=np.uint32)
        sta_code = np.zeros(0, dtype=np.uint32)
        feat = np.zeros((0, 9), dtype=np.float32)
    n_before = int(epoch.size)
    if epoch.size:
        order = np.lexsort((sat_code, sta_code, epoch))
        epoch = epoch[order]
        sat_code = sat_code[order]
        sta_code = sta_code[order]
        feat = feat[order]
        same = (
            (epoch[1:] == epoch[:-1])
            & (sat_code[1:] == sat_code[:-1])
            & (sta_code[1:] == sta_code[:-1])
        ) if epoch.size > 1 else np.zeros(0, dtype=bool)
        keep = np.empty(epoch.size, dtype=bool)
        keep[0] = True
        if epoch.size > 1:
            keep[1:] = ~same
        epoch = epoch[keep]
        sat_code = sat_code[keep]
        sta_code = sta_code[keep]
        feat = feat[keep]
        sat_vals = np.unique(sat_code)
        sta_vals = np.unique(sta_code)
        sat_name = [_decode(c) for c in sat_vals]
        sta_name = [_decode(c) for c in sta_vals]
        sat_order = np.argsort(np.asarray(sat_name), kind='mergesort')
        sta_order = np.argsort(np.asarray(sta_name), kind='mergesort')
        sat_rank = np.empty(sat_vals.size, dtype=np.int32)
        sta_rank = np.empty(sta_vals.size, dtype=np.int32)
        sat_rank[sat_order] = np.arange(sat_vals.size, dtype=np.int32)
        sta_rank[sta_order] = np.arange(sta_vals.size, dtype=np.int32)
        sat = sat_rank[np.searchsorted(sat_vals, sat_code)]
        sta = sta_rank[np.searchsorted(sta_vals, sta_code)]
        sat_id = [sat_name[int(i)] for i in sat_order]
        sta_lat = np.empty(sta_vals.size, dtype=np.float64)
        sta_lon = np.empty(sta_vals.size, dtype=np.float64)
        code_to_ll = {int(c): (float(la), float(lo)) for c, la, lo in zip(uniq, lat_u, lon_u)}
        for new_i, old_i in enumerate(sta_order):
            sta_lat[new_i], sta_lon[new_i] = code_to_ll[int(sta_vals[int(old_i)])]
        sid = station_ids(sta_lon, sta_lat)
    else:
        sat = np.zeros(0, dtype=np.int32)
        sta = np.zeros(0, dtype=np.int32)
        sid = []
        sat_id = []
    _write_day(out_path, N_EPOCH, epoch, sat, sta, feat, sid, sat_id, 'nc')
    log(
        f'{os.path.basename(path)}  {when:%Y-%m-%d}  nc  记录 {n_raw}  射线 {epoch.size}  '
        f'重复去掉 {n_before - epoch.size}  STEC>{stec_max:g} 丢掉 {n_hi}  '
        f'-> {os.path.basename(out_path)}'
    )


def _tasks(tec_dir, out_dir, only_date):
    mats = {}
    ncs = {}
    for name in os.listdir(tec_dir):
        if name in ('prepared', 'prepared_probe', 'prepared_2024', 'GPSDATA_2025_by_DOY'):
            continue
        path = os.path.join(tec_dir, name)
        if not os.path.isfile(path):
            continue
        if name.startswith('CMONOC_TEC_IPP_') and name.endswith('.mat'):
            ymd = date_from_mat_name(path).strftime('%Y%m%d')
            mats[ymd] = path
        elif _NC_NAME.match(name):
            ymd = _nc_date(path).strftime('%Y%m%d')
            ncs[ymd] = path
    days = sorted(set(mats) | set(ncs))
    if only_date:
        days = [d for d in days if d == only_date]
    jobs = []
    for ymd in days:
        out_path = os.path.join(out_dir, f'{ymd}.npz')
        if ymd in mats:
            jobs.append(('mat', mats[ymd], out_path, ymd))
            if ymd in ncs:
                log(f'{ymd} 已有 mat，跳过 {os.path.basename(ncs[ymd])}')
        else:
            jobs.append(('nc', ncs[ymd], out_path, ymd))
    return jobs


def main(argv=None):
    p = argparse.ArgumentParser(description='把 mat 和 nc 的实测 STEC 收成 Adap/TEC/prepared')
    p.add_argument('--tec-dir', default=TEC_DIR)
    p.add_argument('--output-dir', default=OUT_DIR)
    p.add_argument('--stec-max', type=float, default=STEC_MAX, help='保留的 STEC 上限，TECU')
    p.add_argument('--date', default=None, help='只处理这一天，YYYYMMDD')
    p.add_argument('--overwrite', action='store_true', help='覆盖已有的 npz')
    args = p.parse_args(argv)
    tec_dir = os.path.abspath(args.tec_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    jobs = _tasks(tec_dir, out_dir, args.date)
    if not jobs:
        log(f'没有可处理的 mat 或 nc: {tec_dir}')
        return 1
    log(f'待处理 {len(jobs)} 天  输出 {out_dir}  STEC (0, {args.stec_max:g}] TECU')
    n_skip = 0
    for kind, src, dst, _ymd in jobs:
        if os.path.isfile(dst) and not args.overwrite:
            n_skip += 1
            continue
        if kind == 'mat':
            process_mat(src, dst, args.stec_max)
        else:
            process_nc(src, dst, args.stec_max)
    if n_skip:
        log(f'已有输出，跳过 {n_skip} 天')
    log('完成')
    return 0


if __name__ == '__main__':
    sys.exit(main())
