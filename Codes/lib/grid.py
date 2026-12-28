from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

RE_SPHERE = 6378137.0
DTOR = np.pi / 180.0
RADEG = 180.0 / np.pi


def latlon2raz(point_lat, point_lng, origin_lat, origin_lng, re=RE_SPHERE):
    point_lat = np.asarray(point_lat, dtype=np.float64)
    point_lng = np.asarray(point_lng, dtype=np.float64)

    bore_lat = origin_lat
    bore_long = 180.0
    lon = point_lng + 180.0 - origin_lng

    chi = DTOR * (90.0 - bore_lat)
    rlat = DTOR * point_lat
    rlon = DTOR * lon

    coschi = np.cos(chi)
    sinchi = np.sin(chi)
    coslat = np.cos(rlat)
    coslon = np.cos(rlon)
    sinlat = np.sin(rlat)
    sinlon = np.sin(rlon)

    y = sinlon * coslat
    x = coslon * coslat * coschi + sinchi * sinlat

    geo_lat = np.arcsin(coschi * sinlat - coslon * coslat * sinchi) / DTOR
    geo_long = np.arctan2(y, x) / DTOR + bore_long

    azimuth = 180.0 - geo_long
    azimuth = np.mod(azimuth + 360.0, 360.0)
    rng = np.abs(90.0 - geo_lat) * DTOR * re

    return rng, azimuth


def raz2latlon(rng, azim, origin_lat, origin_long, re=RE_SPHERE):
    rng = np.asarray(rng, dtype=np.float64)
    azim = np.asarray(azim, dtype=np.float64)

    latbore = np.pi / 2.0 - rng / re
    longbore = DTOR * (180.0 - azim)

    chi = DTOR * (90.0 - origin_lat)
    coschi = np.cos(chi)
    sinchi = np.sin(chi)
    coslatb = np.cos(latbore)
    coslonb = np.cos(longbore)
    sinlatb = np.sin(latbore)
    sinlonb = np.sin(longbore)

    geo_lat = RADEG * np.arcsin(coschi * sinlatb - coslonb * coslatb * sinchi)
    y = sinlonb * coslatb
    x = coslonb * coslatb * coschi + sinchi * sinlatb
    geo_long = RADEG * np.arctan2(y, x) + origin_long

    return geo_lat, geo_long

N_NODES = 100
N_HEIGHT = 100
LON_MIN, LON_MAX = 83.12, 145.68
LAT_MIN, LAT_MAX = 3.55, 57.45
HEIGHT_MIN_KM, HEIGHT_MAX_KM = 90.0, 1000.0


def lonlat_to_xy(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    rng, az = latlon2raz(lat, lon, LAT_MIN, LON_MIN)
    rng_km = rng / 1000.0
    az_rad = np.radians(az)
    x = rng_km * np.sin(az_rad)
    y = rng_km * np.cos(az_rad)
    return x, y

_CORNER_X, _CORNER_Y = lonlat_to_xy(
    np.array([LON_MIN, LON_MAX, LON_MIN, LON_MAX], dtype=np.float64),
    np.array([LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX], dtype=np.float64),
)
X_MAX_KM = float(np.max(_CORNER_X))
Y_MAX_KM = float(np.max(_CORNER_Y))
Z_MAX_KM = HEIGHT_MAX_KM - HEIGHT_MIN_KM


def xy_to_lonlat(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rng_m = np.sqrt(x ** 2 + y ** 2) * 1000.0
    az = np.degrees(np.arctan2(x, y))
    az = np.mod(az, 360.0)
    geo_lat, geo_lon = raz2latlon(rng_m, az, LAT_MIN, LON_MIN)
    return geo_lon, geo_lat

HM_HINGE_KM = 150.0


def _hermite_scalar(t, y0, y1, m0, m1, dx):
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * dx * m0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * dx * m1
    )


def _pchip_m1(dx0, dx1, dlt0, dlt1):
    if dlt0 * dlt1 > 0.0:
        w1 = 2.0 * dx1 + dx0
        w2 = dx1 + 2.0 * dx0
        return (w1 + w2) / (w1 / dlt0 + w2 / dlt1)
    return 0.0


def _hq_at(h, hinge, hm_new, hm_old, h1, linear):
    if h <= hinge:
        return h
    if linear:
        if h <= hm_new:
            return hinge + (h - hinge) * (hm_old - hinge) / (hm_new - hinge)
        return hm_old + (h - hm_new) * (h1 - hm_old) / (h1 - hm_new)
    dx0 = hm_new - hinge
    dx1 = h1 - hm_new
    dlt0 = (hm_old - hinge) / dx0
    dlt1 = (h1 - hm_old) / dx1
    m0 = dlt0
    m1 = _pchip_m1(dx0, dx1, dlt0, dlt1)
    m2 = dlt1
    if h < hm_new:
        t = (h - hinge) / dx0
        return _hermite_scalar(t, hinge, hm_old, m0, m1, dx0)
    t = (h - hm_new) / dx1 if dx1 != 0.0 else 0.0
    return _hermite_scalar(t, hm_old, h1, m1, m2, dx1)


def _warp_volume_py(ne, height, d_km, hinge_km, linear):
    nx, ny, nz = ne.shape
    ne2 = np.ascontiguousarray(ne, dtype=np.float64).reshape(nx * ny, nz)
    out = np.empty_like(ne2)
    h0 = float(height[0])
    h1 = float(height[-1])
    for i in range(nx * ny):
        col = ne2[i]
        k_peak = int(np.argmax(col))
        hm_old = float(height[k_peak])
        hm_new = hm_old + d_km
        hinge = min(float(hinge_km), hm_old - 20.0, hm_new - 20.0)
        hinge = max(hinge, h0 + 5.0)
        hm_new = min(max(hm_new, hinge + 15.0), h1 - 10.0)
        ok = (
            (hinge + 10.0 < min(hm_old, hm_new))
            and (max(hm_old, hm_new) + 5.0 < h1)
            and (abs(hm_new - hm_old) > 0.5)
        )
        if not ok:
            out[i] = col
            continue
        hq = np.empty(nz, dtype=np.float64)
        for iz in range(nz):
            hq[iz] = _hq_at(float(height[iz]), hinge, hm_new, hm_old, h1, linear)
        out[i] = np.interp(hq, height, col)
        np.maximum(out[i], 0.0, out=out[i])
    return out.reshape(nx, ny, nz)

try:
    from numba import njit

    @njit(cache=True)
    def _warp_volume_nb(ne, height, d_km, hinge_km, linear):
        nx, ny, nz = ne.shape
        out = np.empty((nx, ny, nz), dtype=np.float64)
        h0 = height[0]
        h1 = height[-1]
        for ix in range(nx):
            for iy in range(ny):
                vmax = ne[ix, iy, 0]
                k_peak = 0
                for iz in range(1, nz):
                    v = ne[ix, iy, iz]
                    if v > vmax:
                        vmax = v
                        k_peak = iz
                hm_old = height[k_peak]
                hm_new = hm_old + d_km
                hinge = hinge_km
                if hm_old - 20.0 < hinge:
                    hinge = hm_old - 20.0
                if hm_new - 20.0 < hinge:
                    hinge = hm_new - 20.0
                if hinge < h0 + 5.0:
                    hinge = h0 + 5.0
                if hm_new < hinge + 15.0:
                    hm_new = hinge + 15.0
                if hm_new > h1 - 10.0:
                    hm_new = h1 - 10.0
                ok = (
                    (hinge + 10.0 < hm_old)
                    and (hinge + 10.0 < hm_new)
                    and (hm_old + 5.0 < h1)
                    and (hm_new + 5.0 < h1)
                    and (abs(hm_new - hm_old) > 0.5)
                )
                if not ok:
                    for iz in range(nz):
                        out[ix, iy, iz] = ne[ix, iy, iz]
                    continue
                dx0 = hm_new - hinge
                dx1 = h1 - hm_new
                dlt0 = (hm_old - hinge) / dx0
                dlt1 = (h1 - hm_old) / dx1
                m0 = dlt0
                m2 = dlt1
                if dlt0 * dlt1 > 0.0:
                    w1 = 2.0 * dx1 + dx0
                    w2 = dx1 + 2.0 * dx0
                    m1 = (w1 + w2) / (w1 / dlt0 + w2 / dlt1)
                else:
                    m1 = 0.0
                k = 0
                for iz in range(nz):
                    h = height[iz]
                    if h <= hinge:
                        hq = h
                    elif linear:
                        if h <= hm_new:
                            hq = hinge + (h - hinge) * (hm_old - hinge) / dx0
                        else:
                            hq = hm_old + (h - hm_new) * (h1 - hm_old) / dx1
                    elif h < hm_new:
                        t = (h - hinge) / dx0
                        t2 = t * t
                        t3 = t2 * t
                        hq = (
                            (2.0 * t3 - 3.0 * t2 + 1.0) * hinge
                            + (t3 - 2.0 * t2 + t) * dx0 * m0
                            + (-2.0 * t3 + 3.0 * t2) * hm_old
                            + (t3 - t2) * dx0 * m1
                        )
                    else:
                        t = (h - hm_new) / dx1 if dx1 != 0.0 else 0.0
                        t2 = t * t
                        t3 = t2 * t
                        hq = (
                            (2.0 * t3 - 3.0 * t2 + 1.0) * hm_old
                            + (t3 - 2.0 * t2 + t) * dx1 * m1
                            + (-2.0 * t3 + 3.0 * t2) * h1
                            + (t3 - t2) * dx1 * m2
                        )
                    if hq <= height[0]:
                        val = ne[ix, iy, 0]
                    elif hq >= height[nz - 1]:
                        val = ne[ix, iy, nz - 1]
                    else:
                        while k < nz - 2 and height[k + 1] < hq:
                            k += 1
                        while k > 0 and height[k] > hq:
                            k -= 1
                        z0 = height[k]
                        z1 = height[k + 1]
                        w = (hq - z0) / (z1 - z0) if z1 != z0 else 0.0
                        val = ne[ix, iy, k] * (1.0 - w) + ne[ix, iy, k + 1] * w
                    if val < 0.0:
                        val = 0.0
                    out[ix, iy, iz] = val
        return out

    _HAS_WARP_NB = True
except Exception:
    _HAS_WARP_NB = False
    _warp_volume_nb = None


def shift_ne_height(ne, height, d_km, hinge_km=HM_HINGE_KM, mapping='pchip'):
    ne = np.asarray(ne)
    height = np.asarray(height, dtype=np.float64)
    d_km = float(d_km)
    if ne.ndim != 3:
        raise ValueError(f'shift_ne_height 需要 (nx,ny,nz), 得到 {ne.shape}')
    if abs(d_km) < 1e-9 or height.size < 2:
        return ne
    mapping = str(mapping).lower()
    if mapping not in ('pchip', 'linear'):
        raise ValueError(f'未知 mapping={mapping!r}，用 pchip 或 linear')
    linear = mapping == 'linear'
    hinge_km = float(hinge_km)
    ne64 = np.ascontiguousarray(ne, dtype=np.float64)
    if _HAS_WARP_NB:
        out = _warp_volume_nb(ne64, height, d_km, hinge_km, linear)
    else:
        out = _warp_volume_py(ne64, height, d_km, hinge_km, linear)
    return out.astype(ne.dtype, copy=False)
