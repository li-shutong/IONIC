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
import csv
import glob
import math
import re
import time

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from dec import load_decoder
from grid import HEIGHT_MAX_KM, HEIGHT_MIN_KM, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, N_HEIGHT
from param import PARAM_NAME, PARAM_SCALE, encode, height_axis
from trans import TEC2Params

HERE = os.environ.get('ADAP_HERE') or HERE
os.environ['ADAP_HERE'] = HERE
JOINT_SPLIT = os.path.abspath(os.path.join(PKG, 'adap', 'split'))

def _cosmic_xyz(sample):
    lon = np.asarray(sample.get('lon', []), dtype=np.float32)
    lat = np.asarray(sample.get('lat', []), dtype=np.float32)
    h = np.asarray(sample.get('h', []), dtype=np.float32)
    ne = np.asarray(sample.get('ne', []), dtype=np.float32)
    n = int(min(lon.size, lat.size, h.size, ne.size))
    if n <= 0:
        return None
    lon, lat, h, ne = lon[:n], lat[:n], h[:n], ne[:n]
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(h) & np.isfinite(ne) & (ne > 0.0)
    pm = sample.get('pmask')
    if pm is not None:
        pm = np.asarray(pm).astype(bool).ravel()
        if pm.size >= n:
            ok = ok & pm[:n]
    if int(ok.sum()) < 5:
        return None
    return lon[ok], lat[ok], h[ok], ne[ok]


def _at_xy(field, b, ix, iy):
    return field[b, ix, iy]


def _gather_params(params, b, ix, iy):
    return torch.stack(
        [_at_xy(params[:, c], b, ix, iy) for c in range(int(params.shape[1]))],
        dim=-1,
    )


def _decode_unique_ln(params, dec, b, ix, iy):
    n = int(params.shape[-1])
    key = b * (n * n) + ix * n + iy
    uniq, inv = torch.unique(key, sorted=False, return_inverse=True)
    inv = inv.reshape(-1)
    ub = torch.div(uniq, n * n, rounding_mode='floor')
    rem = uniq - ub * (n * n)
    ux = torch.div(rem, n, rounding_mode='floor')
    uy = rem - ux * n
    return dec.column_ln(_gather_params(params, ub, ux, uy))[inv]


def _interp_z(grid, z):
    z0 = z.floor().long()
    z1 = (z0 + 1).clamp(max=grid.shape[-1] - 1)
    w = z - z0.float()
    m = torch.arange(grid.shape[0], device=grid.device)
    return grid[m, z0] * (1.0 - w) + grid[m, z1] * w


def sample_ne_column(params, dec, lon, lat, h, pmask):
    valid = pmask
    out = params.new_zeros(lon.shape)
    if not bool(valid.any()):
        return out
    b, p = torch.where(valid)
    lon_v, lat_v, h_v = lon[b, p], lat[b, p], h[b, p]
    n = int(params.shape[-1]) - 1
    z_n = int(dec.h_feats.shape[0]) - 1
    x = ((lon_v - LON_MIN) / (LON_MAX - LON_MIN) * n).clamp(0, n)
    y = ((lat_v - LAT_MIN) / (LAT_MAX - LAT_MIN) * n).clamp(0, n)
    z = ((h_v - HEIGHT_MIN_KM) / (HEIGHT_MAX_KM - HEIGHT_MIN_KM) * z_n).clamp(0, z_n)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=n), (y0 + 1).clamp(max=n)
    wx, wy = x - x0.float(), y - y0.float()
    n00 = _interp_z(_decode_unique_ln(params, dec, b, x0, y0).exp(), z)
    n10 = _interp_z(_decode_unique_ln(params, dec, b, x1, y0).exp(), z)
    n01 = _interp_z(_decode_unique_ln(params, dec, b, x0, y1).exp(), z)
    n11 = _interp_z(_decode_unique_ln(params, dec, b, x1, y1).exp(), z)
    n0 = n00 * (1.0 - wx) + n10 * wx
    n1 = n01 * (1.0 - wx) + n11 * wx
    out[b, p] = n0 * (1.0 - wy) + n1 * wy
    return out


def sample_ne_field(params, dec, lon, lat, h, pmask):
    vol = dec.decode_volume(params)
    bsz, n_xy, _, n_z = vol.shape
    nxy = n_xy - 1
    nz = n_z - 1
    x = ((lon - LON_MIN) / (LON_MAX - LON_MIN) * nxy).clamp(0, nxy)
    y = ((lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * nxy).clamp(0, nxy)
    z = ((h - HEIGHT_MIN_KM) / (HEIGHT_MAX_KM - HEIGHT_MIN_KM) * nz).clamp(0, nz)
    x0, y0, z0 = x.floor().long(), y.floor().long(), z.floor().long()
    x1 = (x0 + 1).clamp(max=nxy)
    y1 = (y0 + 1).clamp(max=nxy)
    z1 = (z0 + 1).clamp(max=nz)
    xd, yd, zd = x - x0.float(), y - y0.float(), z - z0.float()
    bb = torch.arange(bsz, device=vol.device).unsqueeze(1).expand_as(lon)

    def corner(ix, iy, iz):
        return vol[bb, ix, iy, iz]

    c00 = corner(x0, y0, z0) * (1.0 - xd) + corner(x1, y0, z0) * xd
    c01 = corner(x0, y0, z1) * (1.0 - xd) + corner(x1, y0, z1) * xd
    c10 = corner(x0, y1, z0) * (1.0 - xd) + corner(x1, y1, z0) * xd
    c11 = corner(x0, y1, z1) * (1.0 - xd) + corner(x1, y1, z1) * xd
    c0 = c00 * (1.0 - yd) + c10 * yd
    c1 = c01 * (1.0 - yd) + c11 * yd
    est = c0 * (1.0 - zd) + c1 * zd
    return torch.where(pmask, est, torch.zeros_like(est))


def sample_ne(params, dec, lon, lat, h, pmask):
    if dec.head == 'field':
        return sample_ne_field(params, dec, lon, lat, h, pmask)
    return sample_ne_column(params, dec, lon, lat, h, pmask)


def _mae_rmse(err):
    return err.abs().mean() + err.pow(2).mean().clamp(min=0.0).sqrt()

LOG_EPS = 1e-12
LAMBDA_SMOOTH = 0.05

FORMULA_H0_STATIONS = frozenset((
    '蒲江', '桂林叠彩', '大理宾川', '榆中', '库尔勒', '博罗', '威海文登', '那曲色尼',
))

H0_MODEL_FLOOR_KM = 10.0

PARAM_LOSS_WEIGHT = (1.00, 1.20, 1.40, 0.70, 1.00)


COSMIC_TP_OFFSET = (0.59, 21.7, 21.1, 15.4, 0.50)


SMOOTH_OFFSETS = (1, 2, 4, 8, 16)


def smooth_maps(pred: torch.Tensor) -> torch.Tensor:
    total = None
    for d in SMOOTH_OFFSETS:
        dx = (pred[:, :, d:, :] - pred[:, :, :-d, :]) / d
        dy = (pred[:, :, :, d:] - pred[:, :, :, :-d]) / d
        term = dx.pow(2).mean() + dy.pow(2).mean()
        total = term if total is None else total + term
    return total / len(SMOOTH_OFFSETS)


def smooth_loss(params: torch.Tensor) -> torch.Tensor:
    scale = torch.tensor(PARAM_SCALE, device=params.device).view(1, -1, 1, 1)
    return smooth_maps(params / scale)


import data as iono


def log(msg):
    print(msg, flush=True)


def _station_of(sample):
    name = str(sample.get('name', ''))
    return name.split('/', 1)[0] if name else ''


def tighten_h0_mask(sample, params, mask):
    mask = np.asarray(mask, dtype=bool).copy()
    if _station_of(sample) in FORMULA_H0_STATIONS:
        mask[3] = False
    if mask[3] and float(np.asarray(params).reshape(-1)[3]) < H0_MODEL_FLOOR_KM:
        mask[3] = False
    return mask


def _mask_joint_param_roles(samples):
    kinds = {int(s['kind']) for s in samples}
    if iono.KIND_IONO not in kinds or iono.KIND_COSMIC not in kinds:
        return
    n_iono = sum(int(s['kind']) == iono.KIND_IONO for s in samples)
    n_cosmic = len(samples) - n_iono
    n_drop_h0 = 0
    n_h0 = 0
    for s in samples:
        mask = np.asarray(s['tp_mask'], dtype=bool).copy()
        if int(s['kind']) == iono.KIND_IONO:
            if mask[3]:
                n_drop_h0 += 1
            mask[3] = False
        else:
            keep = bool(mask[3])
            mask[0] = mask[1] = mask[2] = mask[4] = False
            if keep:
                n_h0 += 1
        s['tp_mask'] = mask
    log(f'联合口径: 垂测 {n_iono} 去掉 H0 {n_drop_h0}  掩星 {n_cosmic} 只留 H0 {n_h0}')


class _ViaCpu(torch.autograd.Function):

    @staticmethod
    def forward(ctx, tensor, dst):
        ctx.src = tensor.device
        dst_dev = torch.device(dst)
        if tensor.device == dst_dev:
            return tensor
        return tensor.cpu().contiguous().to(dst_dev)

    @staticmethod
    def backward(ctx, grad):
        if grad.device == ctx.src:
            return grad, None
        return grad.cpu().contiguous().to(ctx.src), None


def _via_cpu(tensor, device):
    device = torch.device(device)
    if tensor.device == device:
        return tensor
    return _ViaCpu.apply(tensor, str(device))


class HostDataParallel(nn.Module):

    def __init__(self, module, device_ids):
        super().__init__()
        self.device_ids = [int(i) for i in device_ids]
        self.module = module
        self._replicas = [module]
        src_state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
        for d in self.device_ids[1:]:
            log(f'cuda:{d} 经 CPU 拷模型，不开 P2P')
            replica = type(module)()
            replica.load_state_dict(src_state)
            replica.to(torch.device(f'cuda:{d}'))
            replica.eval()
            torch.cuda.synchronize(d)
            log(f'cuda:{d} {torch.cuda.get_device_name(d)} 模型已上卡')
            self._replicas.append(replica)

    def sync_weights(self):
        for replica in self._replicas[1:]:
            for dst, src in zip(replica.parameters(), self.module.parameters()):
                dst.data.copy_(src.data.to(device=dst.device))
            for dst, src in zip(replica.buffers(), self.module.buffers()):
                dst.data.copy_(src.data.to(device=dst.device))

    def reduce_grads(self):
        for replica in self._replicas[1:]:
            for p0, p1 in zip(self.module.parameters(), replica.parameters()):
                if p1.grad is None:
                    continue
                g = p1.grad.to(device=p0.device)
                p0.grad = g if p0.grad is None else p0.grad.add_(g)
                p1.grad = None

    def forward(self, *args):
        n = len(self.device_ids)
        batch = int(args[0].shape[0])
        if batch < n:
            return self.module(*args)
        chunks = [torch.chunk(a, n, dim=0) for a in args]
        n_used = len(chunks[0])
        devices = [torch.device(f'cuda:{self.device_ids[i]}') for i in range(n_used)]
        inputs = [
            tuple(_via_cpu(chunks[j][i].contiguous(), devices[i]) for j in range(len(args)))
            for i in range(n_used)
        ]
        outs = nn.parallel.parallel_apply(
            self._replicas[:n_used],
            inputs,
            devices=[self.device_ids[i] for i in range(n_used)],
        )
        home = args[0].device
        return torch.cat([_via_cpu(o, home) for o in outs], dim=0)


def _is_parallel(model):
    return isinstance(model, (nn.DataParallel, HostDataParallel))


def _raw_model(model):
    return model.module if _is_parallel(model) else model


def _bring_up_cuda(gpu_ids):
    queued = getattr(torch.cuda, '_queued_calls', None)
    if queued is not None:
        queued.clear()
    torch.cuda.can_device_access_peer = lambda *args, **kwargs: False
    device = torch.device(f'cuda:{gpu_ids[0]}')
    log(f'CUDA set_device {device}，只起这一张')
    torch.cuda.set_device(device)
    x = torch.zeros((), device=device)
    torch.cuda.synchronize(device)
    log(f'{torch.cuda.get_device_name(device)} 空算通过')
    del x
    return device


def sample_map(field, lon, lat):
    n = field.shape[-1] - 1
    x = ((lon - LON_MIN) / (LON_MAX - LON_MIN) * n).clamp(0, n)
    y = ((lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * n).clamp(0, n)
    x0 = x.floor().long()
    y0 = y.floor().long()
    x1 = (x0 + 1).clamp(max=n)
    y1 = (y0 + 1).clamp(max=n)
    wx = x - x0.float()
    wy = y - y0.float()
    b = torch.arange(field.shape[0], device=field.device)

    def at(ix, iy):
        return field[b, ix, iy]

    return (
        at(x0, y0) * (1 - wx) * (1 - wy)
        + at(x1, y0) * wx * (1 - wy)
        + at(x0, y1) * (1 - wx) * wy
        + at(x1, y1) * wx * wy
    )


def attach_param_targets(samples, height):
    import numpy as np
    axis = height.detach().cpu().numpy()
    n_use = [0] * 5
    n_h0_formula = 0
    n_h0_floor = 0
    for s in samples:
        if 'tp' in s and 'tp_mask' in s:
            mask = tighten_h0_mask(s, s['tp'], s['tp_mask'])
            s['tp_mask'] = mask
            for p in range(5):
                if mask[p]:
                    n_use[p] += 1
            continue
        params = np.zeros(5, dtype=np.float32)
        mask = np.zeros(5, dtype=bool)
        if bool(s['peak_in']):
            if int(s['kind']) == iono.KIND_IONO:
                h = np.asarray(s['iono_h'], dtype=np.float64)
                ne = np.asarray(s['iono_ne'], dtype=np.float64)
                m = s.get('iono_mask')
            else:
                h = np.asarray(s['h'], dtype=np.float64)
                ne = np.asarray(s['ne'], dtype=np.float64)
                m = s.get('pmask')
            if m is None:
                m = np.ones(np.asarray(h).shape[0], dtype=bool)
            m = np.asarray(m, dtype=bool)
            h, ne = h[m], ne[m]
            ok = np.isfinite(h) & np.isfinite(ne) & (ne > 0.0)
            h, ne = h[ok], ne[ok]
            if h.size >= 5:
                order = np.argsort(h)
                inside = (axis >= h[order].min()) & (axis <= h[order].max())
                if int(inside.sum()) >= 10:
                    col = np.interp(axis[inside], h[order], ne[order]).astype(np.float32)
                    col = np.clip(col, 0.0, None)
                    h_in = torch.from_numpy(axis[inside].astype(np.float32))
                    ne_t = torch.zeros((1, 1, 1, col.size), dtype=torch.float32)
                    ne_t[0, 0, 0] = torch.from_numpy(col)
                    with torch.no_grad():
                        p, flags = encode(ne_t, h_in, return_flags=True)
                    params = p.reshape(5).cpu().numpy()
                    mask = flags.reshape(5).cpu().numpy().astype(bool)
                    if int(s['kind']) == iono.KIND_COSMIC:


                        params -= np.asarray(COSMIC_TP_OFFSET, dtype=np.float64)
        had_h0 = bool(mask[3])
        station = _station_of(s)
        mask = tighten_h0_mask(s, params, mask)
        if had_h0 and not mask[3]:
            if station in FORMULA_H0_STATIONS:
                n_h0_formula += 1
            else:
                n_h0_floor += 1
        s['tp'] = params
        s['tp_mask'] = mask
        for p in range(5):
            if mask[p]:
                n_use[p] += 1
    _mask_joint_param_roles(samples)
    n_use = [0] * 5
    for s in samples:
        mask = np.asarray(s['tp_mask'], dtype=bool)
        for p in range(5):
            if mask[p]:
                n_use[p] += 1
    names = ('foF2', 'hmF2', 'B0', 'H0', 'foE')
    log('锚点可用:  ' + '  '.join(f'{n} {c}/{len(samples)}' for n, c in zip(names, n_use)))
    if n_h0_formula or n_h0_floor:
        log(f'H0 口径: 公式站去掉 {n_h0_formula}  低于地板 {n_h0_floor}')


class ParamTargetDataset(torch.utils.data.Dataset):

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        return {
            'rays': torch.from_numpy(s['rays']),
            'time': torch.from_numpy(s['time']),
            'f107': torch.from_numpy(s['f107']),
            'peak_lon': torch.tensor(float(s['peak_lon']), dtype=torch.float32),
            'peak_lat': torch.tensor(float(s['peak_lat']), dtype=torch.float32),
            'tp': torch.from_numpy(np.asarray(s['tp'], dtype=np.float32)),
            'tp_mask': torch.from_numpy(np.asarray(s['tp_mask'], dtype=bool)),
        }


def collate_param(batch):
    n_max = max(int(b['rays'].shape[0]) for b in batch)
    rays, masks = [], []
    for b in batch:
        r = b['rays']
        n = int(r.shape[0])
        if n == n_max:
            rays.append(r)
            masks.append(torch.ones(n, dtype=torch.bool))
        else:
            rays.append(torch.cat([r, r.new_zeros((n_max - n, r.shape[-1]))], 0))
            masks.append(torch.cat([
                torch.ones(n, dtype=torch.bool),
                torch.zeros(n_max - n, dtype=torch.bool),
            ]))
    return {
        'rays': torch.stack(rays, 0),
        'mask': torch.stack(masks, 0),
        'time': torch.stack([b['time'] for b in batch], 0),
        'f107': torch.stack([b['f107'] for b in batch], 0),
        'peak_lon': torch.stack([b['peak_lon'] for b in batch], 0),
        'peak_lat': torch.stack([b['peak_lat'] for b in batch], 0),
        'tp': torch.stack([b['tp'] for b in batch], 0),
        'tp_mask': torch.stack([b['tp_mask'] for b in batch], 0),
    }


def param_anchor_loss(params, peak_lon, peak_lat, tp, tp_mask):
    scale = torch.tensor(PARAM_SCALE, device=params.device)
    weight = torch.tensor(PARAM_LOSS_WEIGHT, device=params.device)
    total = None
    used = 0.0
    mae = {}
    for p in range(5):
        m = tp_mask[:, p]
        if not bool(m.any()):
            continue
        pred_p = sample_map(params[:, p], peak_lon, peak_lat)
        diff = pred_p[m] - tp[m, p]
        err = diff / scale[p]
        term = err.abs().mean() + torch.sqrt(err.pow(2).mean().clamp(min=0.0))
        w = weight[p]
        total = w * term if total is None else total + w * term
        used = used + w
        mae[p] = float(diff.abs().mean())
    if used == 0:
        return params.sum() * 0.0, mae
    return total / used, mae


def _apply_step(model, optimizer, scaler, pending, accum_steps):
    raw = _raw_model(model)
    if isinstance(model, HostDataParallel):
        model.reduce_grads()
    if pending != accum_steps:
        factor = accum_steps / pending
        if scaler is not None:
            scaler.unscale_(optimizer)
        for p in raw.parameters():
            if p.grad is not None:
                p.grad.mul_(factor)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
    elif scaler is None:
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        optimizer.step()
    else:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    if isinstance(model, HostDataParallel):
        model.sync_weights()
    optimizer.zero_grad(set_to_none=True)




def save_link(path, model, epoch, val_loss, optimizer=None, scheduler=None, scaler=None):
    raw = _raw_model(model)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {'link': raw.state_dict(), 'epoch': int(epoch), 'val_loss': float(val_loss)}
    if optimizer is not None:
        payload['opt'] = optimizer.state_dict()
    if scheduler is not None:
        payload['sched'] = scheduler.state_dict()
    if scaler is not None:
        payload['scaler'] = scaler.state_dict()
    torch.save(payload, path)


def _history_rows(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def _best_and_stale(rows):
    best = float('inf')
    stale = 0
    for row in rows:
        val = float(row['val_loss'])
        if val < best:
            best = val
            stale = 0
        else:
            stale += 1
    return best, stale


def _align_schedule(opt, sched, resume_epoch, saved, hold_lr=None):
    if hold_lr is not None:
        loaded_opt = False
        if saved is not None and 'opt' in saved:
            try:
                opt.load_state_dict(saved['opt'])
                loaded_opt = True
            except Exception as exc:
                log(f'优化器状态对不上，动量从零开始: {exc}')
        for group in opt.param_groups:
            group['lr'] = float(hold_lr)
        return not loaded_opt
    if saved is not None and 'sched' in saved:
        if 'opt' in saved:
            opt.load_state_dict(saved['opt'])
        sched.load_state_dict(saved['sched'])
        if 'opt' not in saved:
            for group, lr in zip(opt.param_groups, sched.get_last_lr()):
                group['lr'] = lr
        return False

    opt._opt_called = True
    for _ in range(resume_epoch):
        sched.step()
    return True


def _day_split():
    import days
    return days

OMNI_CSV_DIR = os.path.join(ROOT, 'OMNI', 'data', 'omni_30min')

if os.path.join(PKG, 'model') not in sys.path:
    sys.path.insert(0, os.path.join(PKG, 'model'))



SOLAR_KEYS = (
    'F10_INDEX',
    'Solar_Lyman_alpha',
    'Vx',
    'flow_speed',
    'ASY_D',
    'Mgs_mach_num',
    'proton_density',
    'T',
    'R',
    'AU_INDEX',
    'ABS_B',
)
SOLAR_NAMES = (
    'F10.7', 'Lyman-alpha', 'Vx', 'Vsw', 'ASY-D',
    'Ma_ms', 'Np', 'Tp', 'R', 'AU', '|B|',
)

SOLAR_RANGE = (
    (65.0, 280.0),
    (0.0075, 0.0105),
    (-800.0, -280.0),
    (280.0, 800.0),
    (0.0, 80.0),
    (2.0, 9.0),
    (0.5, 30.0),
    (1.0e4, 5.0e5),
    (0.0, 250.0),
    (0.0, 400.0),
    (0.0, 25.0),
)
N_SOLAR = len(SOLAR_KEYS)
_JSON_SLOT = re.compile(r'(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})')

_TABLE = None




def _load_table():
    global _TABLE
    if _TABLE is not None:
        return _TABLE
    files = sorted(glob.glob(os.path.join(OMNI_CSV_DIR, 'omni_hro2_30min_2025*.csv')))
    if not files:
        raise FileNotFoundError(f'没有 2025 OMNI CSV: {OMNI_CSV_DIR}')
    with open(files[0], 'r', encoding='utf-8') as f:
        header = f.readline().strip().split(',')
    keep_idx = [header.index(k) for k in SOLAR_KEYS]
    dt_i = header.index('datetime')
    stamps, rows = [], []
    for path in files:
        with open(path, 'r', encoding='utf-8') as f:
            next(f)
            for line in f:
                parts = line.rstrip('\n').split(',')
                if len(parts) <= max(keep_idx):
                    continue
                stamps.append(np.datetime64(parts[dt_i].replace(' ', 'T')))
                rec = []
                for i in keep_idx:
                    tok = parts[i]
                    if tok == '':
                        rec.append(np.nan)
                        continue
                    try:
                        rec.append(float(tok))
                    except ValueError:
                        rec.append(np.nan)
                rows.append(rec)
    data = np.asarray(rows, dtype=np.float64)
    stamps = np.asarray(stamps, dtype='datetime64[m]')
    order = np.argsort(stamps)
    stamps, data = stamps[order], data[order]
    uniq = np.ones(stamps.size, dtype=bool)
    uniq[1:] = stamps[1:] != stamps[:-1]
    stamps, data = stamps[uniq], data[uniq]
    med = np.nanmedian(data, axis=0)
    stamps_m = stamps.astype('datetime64[m]').astype(np.int64)
    index = {int(t): i for i, t in enumerate(stamps_m)}
    _TABLE = {
        'stamps': stamps, 'stamps_m': stamps_m, 'data': data, 'med': med, 'index': index,
    }
    log(f'solar OMNI {stamps.size} 槽  {N_SOLAR} 路: ' + ', '.join(SOLAR_NAMES))
    return _TABLE


def _lookup_time(t) -> np.ndarray | None:
    table = _load_table()
    key = int(np.datetime64(t, 'm').astype(np.int64))
    j = table['index'].get(key)
    if j is None:
        dist = np.abs(table['stamps_m'] - key)
        j = int(dist.argmin())
        if int(dist[j]) > 120:
            return None
    vec = table['data'][j].copy()
    miss = ~np.isfinite(vec)
    if miss.all():
        return None
    if miss.any():
        vec[miss] = table['med'][miss]
    return np.ascontiguousarray(vec, dtype=np.float32)


def solar_at_stem(stem: str) -> np.ndarray | None:
    if len(stem) < 15 or stem[8] != '_':
        return None
    day, hms = stem[:8], stem[9:15]
    hour = int(hms[:2])
    minute = 0 if int(hms[2:4]) < 30 else 30
    t = np.datetime64(f'{day[:4]}-{day[4:6]}-{day[6:8]}') + np.timedelta64(hour * 60 + minute, 'm')
    return _lookup_time(t)


def solar_at_json(path) -> np.ndarray | None:
    if not path:
        return None
    name = os.path.splitext(os.path.basename(str(path)))[0]
    matched = _JSON_SLOT.search(name)
    if matched is None:
        return None
    t = np.datetime64(
        f'{matched.group(1)}T{matched.group(2)}:{matched.group(3)}:{matched.group(4)}'
    )
    return _lookup_time(t)


def attach_solar(samples):
    out = []
    n_drop = n_json = n_stem = 0
    for s in samples:
        vec = solar_at_json(s.get('_omni_json'))
        if vec is None:
            vec = solar_at_stem(str(s.get('stem', '')))
            if vec is not None:
                n_stem += 1
        else:
            n_json += 1
        if vec is None:
            n_drop += 1
            continue
        orig = np.asarray(s.get('f107', np.nan), dtype=np.float32).reshape(-1)
        if orig.size >= 1 and np.isfinite(orig[0]) and float(orig[0]) > 0.0:
            vec = np.array(vec, dtype=np.float32, copy=True)
            vec[0] = orig[0]
        s = dict(s)
        s.pop('_omni_json', None)
        s['f107'] = vec
        out.append(s)
    log(f'solar 向量 {len(out)} / {len(samples)}  JSON槽 {n_json}  stem槽 {n_stem}  丢掉 {n_drop}')
    return out


def wrap_materialize():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import days as sc
    orig = sc.materialize
    if getattr(orig, '_solar', False):
        return

    def wrapped(rows, meta=None, desc='读样本'):
        samples = orig(rows, meta, desc)
        path_of = {}
        for row in rows:
            path_of.setdefault(str(row.stem), getattr(row, 'f107', ''))
        for s in samples:
            s['_omni_json'] = path_of.get(str(s.get('stem', '')), '')
        return attach_solar(samples)

    wrapped._solar = True
    sc.materialize = wrapped
    for _name, mod in list(sys.modules.items()):
        if getattr(mod, 'materialize', None) is orig:
            mod.materialize = wrapped


class ScalarEncoder(nn.Module):

    def __init__(self, embed_dim: int, vmin: float, vmax: float):
        super().__init__()
        self.register_buffer('vmin', torch.tensor(float(vmin)))
        self.register_buffer('vmax', torch.tensor(float(vmax)))
        self.token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.proj = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = x.reshape(x.shape[0]).float()
        span = (self.vmax - self.vmin).clamp(min=1e-6)
        u = ((x - self.vmin) / span).clamp(0.0, 1.0)
        feat = torch.stack(
            [
                torch.sin(math.pi * u),
                torch.cos(math.pi * u),
                torch.sin(2.0 * math.pi * u),
                torch.cos(2.0 * math.pi * u),
            ],
            dim=-1,
        )
        emb = self.proj(feat).unsqueeze(1)
        token = self.token.expand(x.shape[0], -1, -1) + emb
        return token, emb


class SolarTEC2Params(TEC2Params):

    def __init__(self):
        super().__init__()
        dim = int(self.front.embed_dim)
        self.solar_encoders = nn.ModuleList(
            [ScalarEncoder(dim, lo, hi) for lo, hi in SOLAR_RANGE]
        )
        self.solar_encoders[0].load_state_dict(
            self.front.f107_encoder.state_dict(), strict=False,
        )

    def load_state_dict(self, state_dict, strict=True):
        has_solar = any(k.startswith('solar_encoders.') for k in state_dict)
        missing, unexpected = super().load_state_dict(state_dict, strict=False)
        if (not has_solar) and any(k.startswith('front.f107_encoder.') for k in state_dict):
            f107 = {
                k.split('front.f107_encoder.', 1)[1]: v
                for k, v in state_dict.items()
                if k.startswith('front.f107_encoder.')
            }
            self.solar_encoders[0].load_state_dict(f107, strict=False)
            log('solar 通道0 从预训练 F10.7 编码器载入')
        miss_solar = [k for k in missing if k.startswith('solar_encoders.')]
        miss_new = [k for k in miss_solar if not k.startswith('solar_encoders.0.')]
        extra = [k for k in unexpected if not k.startswith('solar_encoders.')]
        if extra:
            log('solar 载入多余键: ' + ', '.join(extra[:8]))
        if miss_new:
            log(f'solar 新编码器随机初始化 {len(miss_new)} 个张量')
        return [], []

    def encode_solar(self, rays: Tensor, time: Tensor, solar: Tensor, mask: Tensor) -> Tensor:
        front = self.front
        batch = rays.shape[0]
        ray_tokens = front.ray_encoder(rays)
        time_token, time_bias = front.time_encoder(time)
        if solar.ndim == 1:
            solar = solar.unsqueeze(-1)
        if int(solar.shape[-1]) == 1:
            pad = solar.new_zeros(batch, N_SOLAR)
            pad[:, :1] = solar
            solar = pad
        elif int(solar.shape[-1]) != N_SOLAR:
            raise RuntimeError(f'solar 通道数 {solar.shape[-1]}，期望 {N_SOLAR}')
        tokens = [time_token]
        ray_tokens = ray_tokens + time_bias
        for i, enc in enumerate(self.solar_encoders):
            tok, bias = enc(solar[:, i])
            tokens.append(tok)
            ray_tokens = ray_tokens + bias
        tokens = torch.cat(tokens + [ray_tokens], dim=1)
        n_cond = 1 + N_SOLAR
        cond_valid = torch.zeros(batch, n_cond, dtype=torch.bool, device=mask.device)
        key_padding_mask = torch.cat([cond_valid, ~mask.bool()], dim=1)
        for blk in front.ray_blocks:
            tokens = blk(tokens, key_padding_mask=key_padding_mask)
        tokens = front.ray_norm(tokens)
        pos = front.query_pos_proj(front.query_fourier(front.query_xyz_n))
        voxels = (front.query_embed + pos).view(1, -1, front.embed_dim).expand(batch, -1, -1)
        for blk in front.voxel_blocks:
            voxels = blk(voxels, tokens, key_padding_mask=key_padding_mask)
        voxels = front.voxel_norm(voxels)
        grid = front.query_grid
        feat = voxels.view(batch, grid, grid, grid, front.embed_dim)
        return feat.permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, rays: Tensor, time: Tensor, f107: Tensor, mask: Tensor) -> Tensor:
        return self.head(self.encode_solar(rays, time, f107, mask))


def patch_loaded_tec2():
    wrap_materialize()
    for mod in list(sys.modules.values()):
        cls = getattr(mod, 'TEC2Params', None)
        if cls is None or not isinstance(cls, type):
            continue
        if cls.__name__ in ('TEC2Params', 'SolarTEC2Params'):
            try:
                mod.TEC2Params = SolarTEC2Params
            except Exception:
                pass


def _flag_missing(argv, flag):
    return flag not in argv


def _add(argv, flag, value):
    if _flag_missing(argv, flag):
        argv += [flag, str(value)]
    return argv


def launch_solar(kind, argv=None, here=None):
    here = os.path.abspath(here or os.environ.get('ADAP_HERE') or '')
    if not here:
        raise RuntimeError('launch_solar 需要 ADAP_HERE，或传入 here=夹子的 adap 目录')
    argv = list(sys.argv[1:] if argv is None else argv)
    if str(kind).lower() != 'joint':
        raise ValueError(kind)
    link = os.path.join(PKG, 'train', 'checkpoints', 'link', 'best.pt')
    split = os.path.join(HERE, 'split')
    wrap_materialize()
    os.environ['ADAP_HERE'] = here
    patch_loaded_tec2()
    global TEC2Params
    TEC2Params = SolarTEC2Params
    argv = _add(argv, '--link', link)
    argv = _add(argv, '--split-dir', split)
    argv = _add(argv, '--ckpt-dir', os.path.join(here, 'checkpoints'))
    if '-h' not in argv and '--help' not in argv:
        log(
            f'微调  从 {link} 开始  '
            f'输入 {N_SOLAR} 路 OMNI（F10.7 + Lyman-α/Vx/Vsw/ASY-D/Ma/Np/Tp/R/AU/|B|）'
        )
    return main(argv)

JOINT_SPLIT = os.path.abspath(os.path.join(PKG, 'adap', 'split'))
KIND_COSMIC = int(iono.KIND_COSMIC)
KIND_IONO = int(iono.KIND_IONO)
LAMBDA_SMOOTH = LAMBDA_SMOOTH
PARAM_NAME = PARAM_NAME
LOG_EPS = LOG_EPS
_EMPTY = np.zeros(0, dtype=np.float32)
NEAR_STATION_KM = 500.0
VOID_LAT = 20.0
LN_BIAS_BELOW = 0.22
LN_BIAS_ABOVE = 0.07






def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1 = np.radians(lat1)[:, None]
    p2 = np.radians(lat2)[None, :]
    dphi = p2 - p1
    dlmb = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _iono_stations(samples):
    lat, lon = [], []
    for s in samples:
        if int(s.get('kind', -1)) != KIND_IONO:
            continue
        la, lo = float(s.get('peak_lat', np.nan)), float(s.get('peak_lon', np.nan))
        if np.isfinite(la) and np.isfinite(lo):
            lat.append(la)
            lon.append(lo)
    if not lat:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    pts = np.unique(np.round(np.column_stack([lat, lon]), 2), axis=0)
    return pts[:, 0], pts[:, 1]


def _point_overlap(c_lat, c_lon, st_lat, st_lon):
    c_lat = np.asarray(c_lat, dtype=np.float64).ravel()
    c_lon = np.asarray(c_lon, dtype=np.float64).ravel()
    if c_lat.size == 0:
        return np.zeros(0, dtype=bool)
    if st_lat.size == 0:
        return np.zeros(c_lat.size, dtype=bool)
    near = _haversine_km(c_lat, c_lon, st_lat, st_lon).min(axis=1) <= NEAR_STATION_KM
    return near & (c_lat >= VOID_LAT)


def prepare_mixed(samples, height):
    _mask_joint_param_roles = lambda _samples: None
    attach_param_targets(samples, height)
    st_lat, st_lon = _iono_stations(samples)
    out = []
    n_iono = n_cosmic = n_drop = n_drop_h0 = 0
    n_ov = n_void = 0
    for s in samples:
        kind = int(s.get('kind', -1))
        s = dict(s)
        if kind == KIND_COSMIC:
            pts = _cosmic_xyz(s)
            if pts is None:
                n_drop += 1
                continue
            s['c_lon'], s['c_lat'], s['c_h'], s['c_ne'] = pts
            s['c_overlap'] = _point_overlap(s['c_lat'], s['c_lon'], st_lat, st_lon)
            s['tp'] = np.zeros(5, dtype=np.float32)
            s['tp_mask'] = np.zeros(5, dtype=bool)
            n_ov += int(s['c_overlap'].sum())
            n_void += int((~s['c_overlap']).sum())
            n_cosmic += 1
        elif kind == KIND_IONO:
            mask = np.asarray(s['tp_mask'], dtype=bool).copy()
            if mask[3]:
                n_drop_h0 += 1
            mask[3] = False
            s['tp_mask'] = mask
            s['c_lon'] = s['c_lat'] = s['c_h'] = s['c_ne'] = _EMPTY
            s['c_overlap'] = np.zeros(0, dtype=bool)
            n_iono += 1
        else:
            n_drop += 1
            continue
        out.append(s)
    log(
        f'联合 垂测 {n_iono}（关掉 H0 {n_drop_h0}）  掩星切点 {n_cosmic}  丢掉 {n_drop}  '
        f'站 {st_lat.size}  切点重叠带 {n_ov}  空区 {n_void}'
    )
    return out


class BalancedKindSampler(torch.utils.data.Sampler):

    def __init__(self, kinds, batch_size, seed=0):
        kinds = [int(k) for k in kinds]
        self.iono = [i for i, k in enumerate(kinds) if k == KIND_IONO]
        self.cosmic = [i for i, k in enumerate(kinds) if k == KIND_COSMIC]
        if not self.iono or not self.cosmic:
            raise ValueError('联合微调需要垂测和掩星两边都有样本')
        self.batch_size = int(batch_size)
        self.n_iono = max(1, (self.batch_size + 1) // 2)
        self.n_cosmic = max(1, self.batch_size - self.n_iono)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self):
        n_b = max(
            math.ceil(len(self.iono) / self.n_iono),
            math.ceil(len(self.cosmic) / self.n_cosmic),
        )
        return n_b * self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        n_b = len(self) // self.batch_size

        def take(pool, n):
            pool = rng.permutation(pool)
            need = n * n_b
            if int(pool.size) >= need:
                return pool[:need]
            reps = int(math.ceil(need / int(pool.size)))
            return np.tile(pool, reps)[:need]

        iono = take(np.asarray(self.iono), self.n_iono).reshape(n_b, self.n_iono)
        cosmic = take(np.asarray(self.cosmic), self.n_cosmic).reshape(n_b, self.n_cosmic)
        for bi in range(n_b):
            mix = np.concatenate([iono[bi], cosmic[bi]])
            rng.shuffle(mix)
            yield from mix.tolist()


class JointDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        return {
            'rays': torch.from_numpy(s['rays']),
            'time': torch.from_numpy(s['time']),
            'f107': torch.from_numpy(s['f107']),
            'kind': torch.tensor(int(s['kind']), dtype=torch.long),
            'peak_lon': torch.tensor(float(s['peak_lon']), dtype=torch.float32),
            'peak_lat': torch.tensor(float(s['peak_lat']), dtype=torch.float32),
            'tp': torch.from_numpy(np.asarray(s['tp'], dtype=np.float32)),
            'tp_mask': torch.from_numpy(np.asarray(s['tp_mask'], dtype=bool)),
            'c_lon': torch.from_numpy(np.ascontiguousarray(s['c_lon'])),
            'c_lat': torch.from_numpy(np.ascontiguousarray(s['c_lat'])),
            'c_h': torch.from_numpy(np.ascontiguousarray(s['c_h'])),
            'c_ne': torch.from_numpy(np.ascontiguousarray(s['c_ne'])),
            'c_overlap': torch.from_numpy(np.ascontiguousarray(s.get('c_overlap', np.zeros(0, dtype=bool)))),
            'peak_hm': torch.tensor(float(s.get('peak_hm', np.nan)), dtype=torch.float32),
            'peak_in': torch.tensor(bool(s.get('peak_in', False)), dtype=torch.bool),
        }


def collate_joint(batch):
    n_max = max(int(b['rays'].shape[0]) for b in batch)
    rays, masks = [], []
    for b in batch:
        r = b['rays']
        n = int(r.shape[0])
        if n == n_max:
            rays.append(r)
            masks.append(torch.ones(n, dtype=torch.bool))
        else:
            rays.append(torch.cat([r, r.new_zeros((n_max - n, r.shape[-1]))], 0))
            masks.append(torch.cat([
                torch.ones(n, dtype=torch.bool),
                torch.zeros(n_max - n, dtype=torch.bool),
            ]))
    p_max = max(int(b['c_ne'].shape[0]) for b in batch)

    def _pad(v, n):
        if n == p_max:
            return v
        return torch.cat([v, v.new_zeros(p_max - n)])

    lons, lats, hs, nes, pmasks, overlaps = [], [], [], [], [], []
    for b in batch:
        n = int(b['c_ne'].shape[0])
        lons.append(_pad(b['c_lon'], n))
        lats.append(_pad(b['c_lat'], n))
        hs.append(_pad(b['c_h'], n))
        nes.append(_pad(b['c_ne'], n))
        ov = b['c_overlap']
        if int(ov.shape[0]) != n:
            ov = torch.zeros(n, dtype=torch.bool)
        pmasks.append(torch.cat([
            torch.ones(n, dtype=torch.bool),
            torch.zeros(p_max - n, dtype=torch.bool),
        ]))
        overlaps.append(torch.cat([
            ov, torch.zeros(p_max - n, dtype=torch.bool),
        ]))
    return {
        'rays': torch.stack(rays, 0),
        'mask': torch.stack(masks, 0),
        'time': torch.stack([b['time'] for b in batch], 0),
        'f107': torch.stack([b['f107'] for b in batch], 0),
        'kind': torch.stack([b['kind'] for b in batch], 0),
        'peak_lon': torch.stack([b['peak_lon'] for b in batch], 0),
        'peak_lat': torch.stack([b['peak_lat'] for b in batch], 0),
        'tp': torch.stack([b['tp'] for b in batch], 0),
        'tp_mask': torch.stack([b['tp_mask'] for b in batch], 0),
        'c_lon': torch.stack(lons, 0),
        'c_lat': torch.stack(lats, 0),
        'c_h': torch.stack(hs, 0),
        'c_ne': torch.stack(nes, 0),
        'pmask': torch.stack(pmasks, 0),
        'c_overlap': torch.stack(overlaps, 0),
        'peak_hm': torch.stack([b['peak_hm'] for b in batch], 0),
        'peak_in': torch.stack([b['peak_in'] for b in batch], 0),
    }


def cosmic_role_loss(est, gt, h, pmask, peak_hm, peak_in, overlap):
    valid = pmask & (gt > 0.0) & torch.isfinite(est) & torch.isfinite(gt)
    if not bool(valid.any()):
        return est.sum() * 0.0, {'ln_rmse': float('nan'), 'n_pt': 0}
    log_est = est.clamp(min=LOG_EPS).log()
    log_gt = gt.clamp(min=LOG_EPS).log()
    gt_peak = gt.masked_fill(~valid, 0.0).amax(dim=1, keepdim=True).clamp(min=LOG_EPS)
    est_peak = est.masked_fill(~valid, 0.0).amax(dim=1, keepdim=True).clamp(min=LOG_EPS).detach()
    dln_rel = (log_est - est_peak.log()) - (log_gt - gt_peak.log())
    peak = peak_hm.unsqueeze(1)
    has_peak = peak_in.unsqueeze(1)
    above = has_peak & (h >= peak)
    below = has_peak & (h <= peak)
    rest = ~has_peak
    bias = torch.where(below, gt.new_full((), LN_BIAS_BELOW), gt.new_zeros(()))
    bias = torch.where(above, gt.new_full((), LN_BIAS_ABOVE), bias)
    bias = torch.where(rest, gt.new_full((), LN_BIAS_BELOW), bias)
    dln_abs = log_est - (log_gt - bias)
    rel_m = valid & overlap & (above | rest)
    abs_m = valid & (~overlap)
    parts = []
    if bool(rel_m.any()):
        parts.append(_mae_rmse(dln_rel[rel_m]))
    if bool((abs_m & below).any()):
        parts.append(_mae_rmse(dln_abs[abs_m & below]))
    if bool((abs_m & above).any()):
        parts.append(_mae_rmse(dln_abs[abs_m & above]))
    if bool((abs_m & rest).any()):
        parts.append(_mae_rmse(dln_abs[abs_m & rest]))
    if not parts:
        return est.sum() * 0.0, {'ln_rmse': float('nan'), 'n_pt': 0}
    loss = torch.stack(parts).mean()
    chunks = []
    if bool(rel_m.any()):
        chunks.append(dln_rel[rel_m])
    if bool(abs_m.any()):
        chunks.append(dln_abs[abs_m])
    err = torch.cat(chunks)
    return loss, {
        'ln_rmse': float(err.pow(2).mean().clamp(min=0.0).sqrt()),
        'n_pt': int(rel_m.sum() + abs_m.sum()),
    }


def mixed_loss(params, dec, batch, lambda_param, lambda_profile):
    kinds = batch['kind']
    iono_ii = torch.where(kinds == KIND_IONO)[0]
    cosmic_ii = torch.where(kinds == KIND_COSMIC)[0]
    zero = params.sum() * 0.0
    param_term = zero
    prof_term = zero
    mae = {}
    mets = {'ln_rmse': float('nan'), 'n_pt': 0}
    if int(iono_ii.numel()) > 0:
        param_term, mae = param_anchor_loss(
            params[iono_ii],
            batch['peak_lon'][iono_ii],
            batch['peak_lat'][iono_ii],
            batch['tp'][iono_ii],
            batch['tp_mask'][iono_ii],
        )
    if int(cosmic_ii.numel()) > 0:
        est = sample_ne(
            params[cosmic_ii], dec,
            batch['c_lon'][cosmic_ii],
            batch['c_lat'][cosmic_ii],
            batch['c_h'][cosmic_ii],
            batch['pmask'][cosmic_ii],
        )
        prof_term, mets = cosmic_role_loss(
            est,
            batch['c_ne'][cosmic_ii],
            batch['c_h'][cosmic_ii],
            batch['pmask'][cosmic_ii],
            batch['peak_hm'][cosmic_ii],
            batch['peak_in'][cosmic_ii],
            batch['c_overlap'][cosmic_ii],
        )
    return (
        float(lambda_param) * param_term + float(lambda_profile) * prof_term,
        mae,
        mets,
    )


def run_epoch(model, dec, loader, optimizer, device, train, amp_dtype, scaler,
              epoch, n_epochs, accum_steps, lambda_smooth, lambda_param, lambda_profile):
    raw = _raw_model(model)
    raw.eval()
    if isinstance(model, HostDataParallel):
        for replica in model._replicas[1:]:
            replica.eval()
    dec.eval()
    sum_loss = 0.0
    sum_ln = 0.0
    n_ln = 0
    sum_mae = [0.0] * 5
    n_mae = [0] * 5
    n = 0
    phase = 'train' if train else 'val'
    bar = tqdm(
        loader, total=len(loader), leave=True, file=sys.stderr, mininterval=0.2,
        ascii=' #', dynamic_ncols=True,
        bar_format='{desc}  |{bar:8}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
        desc=f'{phase:<5} {epoch:02d}/{n_epochs}',
    )
    autocast = iono.autocast_ctx
    pending = 0
    accum_steps = max(1, int(accum_steps))
    if train:
        optimizer.zero_grad(set_to_none=True)
    for batch in bar:
        rays = batch['rays'].to(device, non_blocking=True)
        time_v = batch['time'].to(device, non_blocking=True)
        f107 = batch['f107'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        dev_batch = {
            'kind': batch['kind'].to(device, non_blocking=True),
            'peak_lon': batch['peak_lon'].to(device, non_blocking=True),
            'peak_lat': batch['peak_lat'].to(device, non_blocking=True),
            'tp': batch['tp'].to(device, non_blocking=True),
            'tp_mask': batch['tp_mask'].to(device, non_blocking=True),
            'c_lon': batch['c_lon'].to(device, non_blocking=True),
            'c_lat': batch['c_lat'].to(device, non_blocking=True),
            'c_h': batch['c_h'].to(device, non_blocking=True),
            'c_ne': batch['c_ne'].to(device, non_blocking=True),
            'pmask': batch['pmask'].to(device, non_blocking=True),
            'peak_hm': batch['peak_hm'].to(device, non_blocking=True),
            'peak_in': batch['peak_in'].to(device, non_blocking=True),
            'c_overlap': batch['c_overlap'].to(device, non_blocking=True),
        }
        with torch.set_grad_enabled(train):
            with autocast(device, amp_dtype):
                if _is_parallel(model) and int(rays.shape[0]) < len(model.device_ids):
                    params = model.module(rays, time_v, f107, mask)
                else:
                    params = model(rays, time_v, f107, mask)
            params = params.float()
            anchor, mae, mets = mixed_loss(
                params, dec, dev_batch, lambda_param, lambda_profile,
            )
            loss = anchor + float(lambda_smooth) * smooth_loss(params)
            if train:
                pending += 1
                scaled = loss / accum_steps
                if scaler is None:
                    scaled.backward()
                else:
                    scaler.scale(scaled).backward()
                if pending == accum_steps or n + 1 == len(loader):
                    _apply_step(model, optimizer, scaler, pending, accum_steps)
                    pending = 0
        sum_loss += float(loss.detach())
        for p, v in mae.items():
            if v == v:
                sum_mae[p] += v
                n_mae[p] += 1
        if mets['n_pt'] > 0 and mets['ln_rmse'] == mets['ln_rmse']:
            sum_ln += mets['ln_rmse']
            n_ln += 1
        n += 1
        if n == 1 or n % 20 == 0 or n == len(loader):
            fmt = (3, 1, 1, 1, 3)
            parts = []
            for p in range(5):
                val = sum_mae[p] / n_mae[p] if n_mae[p] else float('nan')
                parts.append(f'{PARAM_NAME[p]} {val:.{fmt[p]}f}')
            ln_show = sum_ln / n_ln if n_ln else float('nan')
            bar.set_description_str(
                f'{phase:<5} {epoch:02d}/{n_epochs}  ' + '  '.join(parts) + f'  ln {ln_show:.3f}',
                refresh=False,
            )
    bar.close()

    def mean(total, count):
        return total / count if count else float('nan')

    return {
        'loss': mean(sum_loss, n),
        'mae': [mean(sum_mae[p], n_mae[p]) for p in range(5)],
        'ln_rmse': mean(sum_ln, n_ln),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description='垂测绝对尺子 + 掩星形态/空区，冻结解码器')
    p.add_argument('--link', default=os.path.join(PKG, 'train', 'checkpoints', 'link', 'best.pt'))
    p.add_argument('--dec', default=os.path.join(PKG, 'train', 'checkpoints', 'dec', 'column', 'best.pt'))
    p.add_argument('--dec-head', default='column', choices=('', 'column', 'field'))
    p.add_argument('--split-dir', default=JOINT_SPLIT)
    p.add_argument('--ckpt-dir', default=os.path.join(HERE, 'checkpoints'))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--resume-epoch', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--accum-steps', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--min-lr', type=float, default=1e-6)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--gpu-ids', default='0,1')
    p.add_argument('--lambda-smooth', type=float, default=LAMBDA_SMOOTH)
    p.add_argument('--lambda-param', type=float, default=1.0, help='垂测五参数项权重')
    p.add_argument('--lambda-profile', type=float, default=1.0, help='掩星切点形态项权重')
    args = p.parse_args(argv)
    if args.resume_epoch < 0:
        log('--resume-epoch 不能是负数')
        return 1
    last_path = os.path.join(args.ckpt_dir, 'last.pt')
    best_path = os.path.join(args.ckpt_dir, 'best.pt')
    history_path = os.path.join(args.ckpt_dir, 'history.csv')
    if not args.resume_epoch and (
        os.path.isfile(best_path) or os.path.isfile(last_path)
        or (os.path.isfile(history_path) and os.path.getsize(history_path) > 0)
    ):
        log(f'{args.ckpt_dir} 里已有微调结果。从头再训会覆盖。对照请先把该目录拷走，或指定 --ckpt-dir')
        return 1
    resume_state = None
    kept_rows = []
    best = float('inf')
    stale = 0
    if args.resume_epoch:
        if args.resume_epoch >= args.epochs:
            log(f'已经完成 {args.resume_epoch} 轮，总共 {args.epochs} 轮，不再训练')
            return 0
        if not os.path.isfile(last_path):
            log(f'找不到已完成的权重 {last_path}')
            return 1
        resume_state = torch.load(last_path, map_location='cpu', weights_only=False)
        saved_epoch = int(resume_state.get('epoch', -1))
        if saved_epoch != args.resume_epoch:
            log(f'{last_path} 是第 {saved_epoch} 轮，和指定的 {args.resume_epoch} 不一致')
            return 1
        kept_rows = [
            row for row in _history_rows(history_path)
            if int(row['epoch']) <= args.resume_epoch
        ]
        best, stale = _best_and_stale(kept_rows)
        if os.path.isfile(best_path):
            saved_best = torch.load(best_path, map_location='cpu', weights_only=False)
            saved_val = float(saved_best['val_loss'])
            if int(saved_best.get('epoch', 0)) <= args.resume_epoch and saved_val < best:
                if not any(row['val_loss'] == f'{saved_val:.6f}' for row in kept_rows):
                    stale = 0
                best = saved_val
        if not kept_rows:
            log('history.csv 里没有这几轮的记录，早停计数从当前最优重新算')
        if stale >= args.patience:
            log(f'验证损失已经连续 {stale} 轮没有下降，不再继续')
            return 0
        log(f'从第 {args.resume_epoch + 1}/{args.epochs} 轮继续，读 {last_path}')
    elif not os.path.isfile(args.link):
        log(f'先等仿真链路训完，找不到 {args.link}')
        return 1
    train_path = os.path.join(args.split_dir, 'train.txt')
    val_path = os.path.join(args.split_dir, 'val.txt')
    if not os.path.isfile(train_path) or not os.path.isfile(val_path):
        log(f'先运行 python split.py，还没有划分: {args.split_dir}')
        return 1
    gpu_ids = [int(x) for x in args.gpu_ids.split(',') if x.strip()]
    day_split = _day_split()
    train_rows, train_meta = day_split.read_list(train_path)
    val_rows, val_meta = day_split.read_list(val_path)
    height = height_axis(N_HEIGHT, HEIGHT_MIN_KM, HEIGHT_MAX_KM)
    train_s = prepare_mixed(day_split.materialize(train_rows, train_meta, desc='训练样本'), height)
    val_s = prepare_mixed(day_split.materialize(val_rows, val_meta, desc='验证样本'), height)
    if len(train_s) < 5 or len(val_s) < 5:
        log(f'训练 {len(train_s)}  验证 {len(val_s)}，样本不足，不训练')
        return 1
    n_train_days = len({row.day for row in train_rows})
    n_val_days = len({row.day for row in val_rows})
    log(
        f'训练 {len(train_s)} 条 / {n_train_days} 天  验证 {len(val_s)} 条 / {n_val_days} 天  '
        f'批 {args.batch_size}  累积 {args.accum_steps}  等效批 {args.batch_size * args.accum_steps}'
    )
    log(
        f'监督 = 垂测 fo/hm/B0/foE（不含 H0）×{args.lambda_param:g} + '
        f'掩星重叠带相对峰上 / 空区校正绝对×{args.lambda_profile:g}  '
        f'解码器冻结({args.dec_head or "auto"})'
    )
    if gpu_ids:
        try:
            device = _bring_up_cuda(gpu_ids)
        except Exception as exc:
            log(f'CUDA 起不来: {exc}')
            return 1
    else:
        device = torch.device('cpu')
    log('在 CPU 建 TEC2Params')
    link = TEC2Params()
    log(f'权重上 {device}')
    link = link.to(device)
    if resume_state is None:
        state = torch.load(args.link, map_location='cpu', weights_only=False)
    else:
        state = resume_state
    link.load_state_dict(state['link'])
    dec = load_decoder(args.dec, device, height.to(device), head=args.dec_head)
    for p in dec.parameters():
        p.requires_grad_(False)
    dec.eval()
    log(f'解码器 {dec.head} 已冻结  {args.dec}')
    if device.type == 'cuda' and len(gpu_ids) > 1:
        link = HostDataParallel(link, gpu_ids)
        where = ','.join(f'cuda:{i}' for i in gpu_ids)
    else:
        where = str(device)
    log(f'设备 {where}')
    amp_dtype, scaler = iono.resolve_amp(device, device.type == 'cuda')
    hold_lr = float(args.min_lr) if args.lr <= args.min_lr else None
    opt = torch.optim.AdamW(
        _raw_model(link).parameters(),
        lr=args.lr if hold_lr is None else hold_lr, weight_decay=0.0,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.epochs, 1), eta_min=args.min_lr if hold_lr is None else hold_lr,
    )
    if args.resume_epoch:
        fresh_momentum = _align_schedule(opt, sched, args.resume_epoch, resume_state, hold_lr=hold_lr)
        if scaler is not None and 'scaler' in resume_state:
            try:
                scaler.load_state_dict(resume_state['scaler'])
            except Exception as exc:
                log(f'AMP scaler 对不上，从新的缩放开始: {exc}')
        lr_now = opt.param_groups[0]['lr']
        if hold_lr is not None:
            log(f'固定学习率 {lr_now:.2e}，从第 {args.resume_epoch + 1}/{args.epochs} 轮再训')
            if fresh_momentum:
                log('这份权重没有优化器状态，动量从零开始')
        elif fresh_momentum:
            log(f'学习率 {lr_now:.2e}。这份权重没有优化器状态，动量从零开始，学习率按已完成的轮数对齐')
        else:
            log(f'学习率 {lr_now:.2e}，优化器状态已恢复')
    train_kinds = [int(s['kind']) for s in train_s]
    val_kinds = [int(s['kind']) for s in val_s]
    train_samp = BalancedKindSampler(train_kinds, args.batch_size, seed=0)
    val_samp = BalancedKindSampler(val_kinds, args.batch_size, seed=1)
    log(
        f'batch 平衡 垂测 {train_samp.n_iono} + 掩星 {train_samp.n_cosmic}，'
        f'一步同时反传两边；主干是 LayerNorm 不是 BN，eval 关掉 DropPath'
    )
    train_loader = DataLoader(
        JointDataset(train_s), batch_size=args.batch_size, sampler=train_samp,
        num_workers=0, pin_memory=True, collate_fn=collate_joint,
    )
    val_loader = DataLoader(
        JointDataset(val_s), batch_size=args.batch_size, sampler=val_samp,
        num_workers=0, pin_memory=True, collate_fn=collate_joint,
    )
    os.makedirs(args.ckpt_dir, exist_ok=True)
    fields = (
        'epoch', 'lr', 'train_loss', 'train_fo', 'train_hm', 'train_b0', 'train_h0', 'train_foe',
        'train_ln', 'val_loss', 'val_fo', 'val_hm', 'val_b0', 'val_h0', 'val_foe', 'val_ln', 'sec',
    )
    log(f'权重 {args.ckpt_dir}')
    fmt = (3, 1, 1, 1, 3)

    def fmt5(m):
        return '  '.join(f'{PARAM_NAME[p]} {m[p]:.{fmt[p]}f}' for p in range(5))

    with open(history_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in kept_rows:
            writer.writerow(row)
        f.flush()
        for epoch in range(args.resume_epoch + 1, args.epochs + 1):
            t0 = time.perf_counter()
            trn = run_epoch(
                link, dec, train_loader, opt, device, True, amp_dtype, scaler,
                epoch, args.epochs, args.accum_steps, args.lambda_smooth,
                args.lambda_param, args.lambda_profile,
            )
            va = run_epoch(
                link, dec, val_loader, None, device, False, amp_dtype, None,
                epoch, args.epochs, 1, args.lambda_smooth,
                args.lambda_param, args.lambda_profile,
            )
            sched.step()
            sec = time.perf_counter() - t0
            lr = opt.param_groups[0]['lr']
            log(
                f'epoch {epoch}/{args.epochs}  lr {lr:.2e}  '
                f'训 {fmt5(trn["mae"])} ln {trn["ln_rmse"]:.3f}  '
                f'验 {fmt5(va["mae"])} ln {va["ln_rmse"]:.3f}  {sec:.0f}s'
            )
            writer.writerow({
                'epoch': epoch, 'lr': f'{lr:.6e}',
                'train_loss': f'{trn["loss"]:.6f}',
                **{f'train_{PARAM_NAME[p].lower().replace("f2", "")}': f'{trn["mae"][p]:.6f}' for p in range(5)},
                'train_ln': f'{trn["ln_rmse"]:.6f}',
                'val_loss': f'{va["loss"]:.6f}',
                **{f'val_{PARAM_NAME[p].lower().replace("f2", "")}': f'{va["mae"][p]:.6f}' for p in range(5)},
                'val_ln': f'{va["ln_rmse"]:.6f}',
                'sec': f'{sec:.1f}',
            })
            f.flush()
            save_link(last_path, link, epoch, va['loss'], opt, sched, scaler)
            if va['loss'] < best:
                best = float(va['loss'])
                stale = 0
                save_link(best_path, link, epoch, va['loss'], opt, sched, scaler)
            else:
                stale += 1
                if stale >= args.patience:
                    log(f'验证损失连续 {args.patience} 轮没有下降，停止')
                    break
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
