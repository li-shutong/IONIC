from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import math

import torch
from torch import Tensor

FOF2_PER_M3 = 1.0 / 1.24e10
B1 = 3.0
HM_E_KM = 120.0
TOP_G = 0.125
TOP_R = 100.0

BOT_RATIO = math.exp(-1.0) / math.cosh(1.0)
PARAM_SCALE = (10.0, 100.0, 50.0, 50.0, 5.0)
PARAM_NAME = ('foF2', 'hmF2', 'B0', 'H0', 'foE')


def height_axis(n: int, h_min: float, h_max: float, device=None, dtype=torch.float32) -> Tensor:
    return torch.linspace(float(h_min), float(h_max), int(n), device=device, dtype=dtype)


def fo_from_nm(nm: Tensor) -> Tensor:
    return torch.sqrt(nm.clamp(min=0.0) * FOF2_PER_M3)


def _view_h(height: Tensor) -> Tensor:
    return height.view(1, 1, 1, -1)


def ne_f2(h: Tensor, hm: Tensor, nm: Tensor, b0: Tensor, h0: Tensor) -> Tensor:
    below = h <= hm
    x = ((hm - h) / b0.clamp(min=5.0)).clamp(0.0, 40.0)
    bot = nm * torch.exp(-x.pow(B1)) / torch.cosh(x)
    top = _top_at(h, hm, nm, h0)
    return torch.where(below, bot, top)


def _interp(ne: Tensor, height: Tensor, h_query: Tensor) -> Tensor:
    n = int(height.shape[0])
    span = (height[-1] - height[0]).clamp(min=1e-6)
    z = ((h_query - height[0]) / span * (n - 1)).clamp(0.0, n - 1 - 1e-4)
    z0 = z.long()
    w = z - z0.float()
    n0 = ne.gather(-1, z0.unsqueeze(-1)).squeeze(-1)
    n1 = ne.gather(-1, (z0 + 1).unsqueeze(-1)).squeeze(-1)
    return n0 * (1.0 - w) + n1 * w


def _top_at(h: Tensor, hm: Tensor, nm: Tensor, h0: Tensor) -> Tensor:
    dh = (h - hm).clamp(min=0.0)
    thick = h0.clamp(min=5.0)
    delta = TOP_G * dh
    denom = thick * (1.0 + (TOP_R * delta) / (TOP_R * thick + delta).clamp(min=1e-6))
    z = (dh / denom).clamp(0.0, 40.0)
    e = torch.exp(z)
    return nm * 4.0 * e / (1.0 + e).pow(2)


def _fit_h0(ne: Tensor, height: Tensor, hm: Tensor, nm: Tensor) -> Tensor:
    href = (hm + 200.0).clamp(float(height[0]) + 1.0, float(height[-1]) - 1.0)
    target = _interp(ne, height, href).clamp(min=0.0)
    usable = (href > hm + 40.0) & (target < 0.95 * nm) & (target > 0.0) & (nm > 0.0)
    lo = torch.full_like(hm, 5.0)
    hi = torch.full_like(hm, 400.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        est = _top_at(href, hm, nm, mid)

        higher = est > target
        hi = torch.where(higher, mid, hi)
        lo = torch.where(higher, lo, mid)
    fitted = 0.5 * (lo + hi)
    return torch.where(usable, fitted, torch.full_like(hm, 50.0)), usable


def _fit_b0(ne: Tensor, height: Tensor, hm: Tensor, nm: Tensor) -> Tensor:
    ratio = ne / nm.clamp(min=1e-8).unsqueeze(-1)
    above = ratio > BOT_RATIO
    n_h = int(height.shape[0])
    trans = above[..., 1:] & ~above[..., :-1]
    h_left = height[:-1]
    valid = trans & (h_left.view(1, 1, 1, -1) < hm.unsqueeze(-1)) & (h_left.view(1, 1, 1, -1) > 180.0)
    idx_grid = torch.arange(n_h - 1, device=ne.device).view(1, 1, 1, -1)
    idx = torch.where(valid, idx_grid, torch.full_like(idx_grid, -1)).amax(dim=-1)
    found = idx >= 0
    idx_c = idx.clamp(min=0)
    h0 = height[idx_c]
    h1 = height[(idx_c + 1).clamp(max=n_h - 1)]
    n0 = ne.gather(-1, idx_c.unsqueeze(-1)).squeeze(-1)
    n1 = ne.gather(-1, (idx_c + 1).clamp(max=n_h - 1).unsqueeze(-1)).squeeze(-1)
    target = BOT_RATIO * nm
    denom = (n1 - n0).clamp(min=1e-12)

    cross = h0 + (target - n0) / denom * (h1 - h0)
    cross = torch.maximum(torch.minimum(cross, torch.maximum(h0, h1)), torch.minimum(h0, h1))
    b0 = (hm - cross).clamp(15.0, 250.0)
    return torch.where(found, b0, torch.full_like(hm, 80.0)), found


def encode(ne: Tensor, height: Tensor, return_flags: bool = False):
    squeeze = ne.dim() == 3
    if squeeze:
        ne = ne.unsqueeze(0)
    if ne.dim() != 4:
        raise ValueError(f'密度形状应为 (B,N,N,Z)，得到 {tuple(ne.shape)}')
    height = height.to(device=ne.device, dtype=ne.dtype)
    k = ne.argmax(dim=-1)
    n_h = int(height.shape[0])
    dh = (height[-1] - height[0]) / max(n_h - 1, 1)
    k_m = k.clamp(1, n_h - 2)
    y0 = ne.gather(-1, (k_m - 1).unsqueeze(-1)).squeeze(-1)
    y1 = ne.gather(-1, k_m.unsqueeze(-1)).squeeze(-1)
    y2 = ne.gather(-1, (k_m + 1).unsqueeze(-1)).squeeze(-1)
    denom = y0 - 2.0 * y1 + y2
    delta = (0.5 * (y0 - y2) / denom.clamp(max=-1e-8)).clamp(-0.5, 0.5)
    curved = (k >= 1) & (k <= n_h - 2) & (denom < 0)
    hm = height[k] + torch.where(curved, delta, torch.zeros_like(delta)) * dh
    nm = torch.where(curved, y1 - 0.25 * (y0 - y2) * delta, y1).clamp(min=1e-8)
    h0, h0_usable = _fit_h0(ne, height, hm, nm)
    b0, b0_found = _fit_b0(ne, height, hm, nm)
    f2 = ne_f2(
        _view_h(height),
        hm.unsqueeze(-1),
        nm.unsqueeze(-1),
        b0.unsqueeze(-1),
        h0.unsqueeze(-1),
    )
    covers_e = float(height[0]) <= HM_E_KM <= float(height[-1])
    if covers_e:
        excess = (_interp(ne, height, torch.full_like(hm, HM_E_KM)) - _interp(f2, height, torch.full_like(hm, HM_E_KM))).clamp(min=0.0)
        foe = fo_from_nm(excess)
    else:

        foe = torch.zeros_like(hm)
    params = torch.stack([fo_from_nm(nm), hm, b0, h0, foe], dim=1)
    if return_flags:
        foe_ok = torch.ones_like(curved) if covers_e else torch.zeros_like(curved)
        flags = torch.stack([curved, curved, b0_found, h0_usable, foe_ok], dim=1)
        if squeeze:
            return params[0], flags[0]
        return params, flags
    if squeeze:
        return params[0]
    return params
