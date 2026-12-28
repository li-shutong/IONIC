from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
LIB = os.path.join(PKG, 'lib')
MODEL = os.path.join(PKG, 'model')
for _p in (HERE, LIB, MODEL):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from paths import DATA as ROOT

import argparse
import csv
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dec import HEADS, ProfileDecoder
from grid import HEIGHT_MAX_KM, HEIGHT_MIN_KM, N_HEIGHT
from param import PARAM_SCALE, encode, height_axis

def _tt():
    import sim
    return sim


def cache_file(cache_dir: str, json_path: str) -> str:
    return os.path.join(cache_dir, os.path.basename(json_path) + '.npz')


class DecVolumeSet(Dataset):

    def __init__(self, paths, cache_dir, native=False):
        self.paths = list(paths)
        self.cache_dir = cache_dir
        self.native = bool(native)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.native:
            ne, _h = _tt().load_density_native(self.paths[idx])
        else:
            ne = _tt().load_density(self.paths[idx])
        cpath = cache_file(self.cache_dir, self.paths[idx])
        if os.path.isfile(cpath):
            blob = np.load(cpath)
            params = torch.from_numpy(blob['params'].astype(np.float32, copy=False))
            return torch.from_numpy(ne), params, torch.tensor(True), idx
        zeros = torch.zeros(5, ne.shape[0], ne.shape[1], dtype=torch.float32)
        return torch.from_numpy(ne), zeros, torch.tensor(False), idx


def save_params(cache_dir: str, json_path: str, params: np.ndarray) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache_file(cache_dir, json_path).replace('.npz', '.tmp.npz'),
             params=params.astype(np.float32, copy=False))
    os.replace(cache_file(cache_dir, json_path).replace('.npz', '.tmp.npz'),
               cache_file(cache_dir, json_path))

import sim as tt

LOG_EPS = 1e-12
CACHE_DIR = os.path.join(HERE, 'cache', 'params')
CACHE_NATIVE = os.path.join(HERE, 'cache', 'params_native')


def log(msg):
    print(msg, flush=True)


def perturb_param_maps(params, scale, sigma, corr):
    if sigma <= 0:
        return params
    iid = torch.randn_like(params)
    noise = iid
    if corr > 0:
        blotch = F.avg_pool2d(iid, kernel_size=5, stride=1, padding=2)
        noise = (1.0 - corr) * iid + corr * blotch
    out = params + sigma * scale * noise
    return torch.stack((
        out[:, 0].clamp(min=0.3),
        out[:, 1].clamp(150.0, 700.0),
        out[:, 2].clamp(min=15.0),
        out[:, 3].clamp(min=10.0),
        out[:, 4].clamp(min=0.0),
    ), dim=1)


class DecStep(nn.Module):

    def __init__(self, dec, height, noise_sigma=0.1, noise_corr=0.5):
        super().__init__()
        self.dec = dec
        self.noise_sigma = float(noise_sigma)
        self.noise_corr = float(noise_corr)
        self.register_buffer('height', height)
        self.register_buffer(
            'param_scale',
            torch.tensor(PARAM_SCALE, dtype=torch.float32).view(1, 5, 1, 1),
        )

    def forward(self, ne, ii, jj, params, has_params):
        ne = ne.float()
        missing = ~has_params
        if bool(missing.any()):
            with torch.no_grad():
                fresh = encode(ne[missing].float(), self.height)
                params = params.clone()
                params[missing] = fresh
        clean = params
        if self.dec.training and self.noise_sigma > 0:
            params = perturb_param_maps(
                params, self.param_scale, self.noise_sigma, self.noise_corr,
            )
        if getattr(self.dec, 'head', 'column') == 'field':
            size = (int(ne.shape[-1]), int(ne.shape[1]), int(ne.shape[2]))
            ln_pred = self.dec.field_ln(params, size=size)
            ln_gt = torch.log(ne.clamp(min=LOG_EPS))
            loss = (ln_pred - ln_gt).pow(2).mean().reshape(1)
            return loss, clean
        ln_pred = self.dec.decode_nodes(params, ii, jj)
        b_idx = torch.arange(ne.shape[0], device=ne.device).unsqueeze(1)
        ln_gt = torch.log(ne[b_idx, ii, jj, :].clamp(min=LOG_EPS))
        loss = (ln_pred - ln_gt).pow(2).mean().reshape(1)
        return loss, clean


def run_epoch(step, dec, loader, paths, opt, height, n_cols, device, train, epoch, n_epochs, desc, cache_dir=CACHE_DIR):
    dec.train(train)
    step.train(train)
    tot = 0.0
    n = 0
    phase = 'train' if train else 'val  '
    bar = tqdm(loader, total=len(loader), leave=True, file=sys.stderr, mininterval=0.2,
               ascii=' #', dynamic_ncols=True,
               bar_format='{desc}  |{bar:8}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
               desc=f'{phase} {epoch:02d}/{n_epochs}')
    for ne, params, has_params, idx in bar:
        ne = ne.to(device, non_blocking=True)
        params = params.to(device, non_blocking=True)
        has_params = has_params.to(device, non_blocking=True)
        b = int(ne.shape[0])
        nxy = int(ne.shape[1])
        ii = torch.randint(0, nxy, (b, n_cols), device=device)
        jj = torch.randint(0, nxy, (b, n_cols), device=device)
        loss, params_out = step(ne, ii, jj, params, has_params)
        if torch.is_tensor(loss) and loss.dim() > 0:
            loss = loss.mean()
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.head_parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            for k in range(b):
                if not bool(has_params[k]):
                    save_params(cache_dir, paths[int(idx[k])], params_out[k].cpu().numpy())
        tot += float(loss.detach())
        n += 1
        if n % 20 == 0 or n == len(loader):
            bar.set_description_str(f'{phase} {epoch:02d}/{n_epochs}  lnMSE {tot / n:.4f}', refresh=False)
    bar.close()
    return tot / max(n, 1)


def full_eval(dec, paths, height, device, batch=2, native=False, cache_dir=CACHE_DIR):
    dec.eval()
    sum_gt = 0.0
    sum_gt2 = 0.0
    sum_err2 = 0.0
    n_vox = 0
    loader = DataLoader(
        DecVolumeSet(paths, cache_dir, native=native),
        batch_size=batch, shuffle=False,
        num_workers=0, pin_memory=device.type == 'cuda',
    )
    bar = tqdm(loader, total=len(loader), leave=True, file=sys.stderr, mininterval=0.5,
               ascii=' #', bar_format='{desc}  |{bar:8}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
    for ne, params, has, _idx in bar:
        ne = ne.to(device)
        params = params.to(device)
        has = has.to(device)
        with torch.no_grad():
            missing = ~has
            if bool(missing.any()):
                fresh = encode(ne[missing].float(), height)
                params = params.clone()
                params[missing] = fresh
            ne_pred = dec.decode_volume(params)
            ln_gt = torch.log(ne.clamp(min=LOG_EPS)).double()
            ln_pr = torch.log(ne_pred.clamp(min=LOG_EPS)).double()
            err = ln_pr - ln_gt
            sum_gt += float(ln_gt.sum())
            sum_gt2 += float(ln_gt.square().sum())
            sum_err2 += float(err.square().sum())
            n_vox += int(ln_gt.numel())
        bar.set_description_str(f'全列还原  ln RMSE {(sum_err2 / max(n_vox, 1)) ** 0.5:.4f}', refresh=False)
    bar.close()
    rmse = (sum_err2 / max(n_vox, 1)) ** 0.5
    mean = sum_gt / max(n_vox, 1)
    ss = sum_gt2 - n_vox * mean * mean
    r2 = 1.0 - sum_err2 / ss if ss > 1e-12 else float('nan')
    return rmse, r2


def main(argv=None):
    p = argparse.ArgumentParser(description='训练五参数剖面解码器')
    p.add_argument('--split-dir', default=os.path.join(ROOT, 'Train', 'Split'))
    p.add_argument(
        '--ckpt-dir', default='',
        help='默认 checkpoints/dec/{head}。field 绝不写入 checkpoints/dec/best.pt',
    )
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--cols-per-vol', type=int, default=2000, help='column 头每体每步抽样列数；field 头忽略')
    p.add_argument('--val-vols', type=int, default=100)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--head', default='column', choices=HEADS, help='发布默认 column。field=整图三维场')
    p.add_argument('--field-width', type=int, default=64, help='field 头 DPT 通道')
    p.add_argument('--lift-hidden', type=int, default=256, help='五参数逐点抬维宽度')
    p.add_argument(
        '--param-noise', type=float, default=0.1,
        help='训练时参数图扰动，单位是 PARAM_SCALE；0 关闭。验证不扰动',
    )
    p.add_argument(
        '--param-noise-corr', type=float, default=0.5,
        help='扰动里斑块（5×5 均值）的比例，其余是格点独立抖动',
    )
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=3e-5)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--batch-size', type=int, default=4, help='双卡各一半。field 在 16G 上 8 会 OOM')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--gpu-ids', default='0,1')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument(
        '--cache-dir', default='',
        help='参数图缓存目录。空则 column 用 cache/params，field 用 cache/params_native。IRI 必须另开目录',
    )
    args = p.parse_args(argv)
    legacy_dec = os.path.abspath(os.path.join(HERE, 'checkpoints', 'dec'))
    cosmic_dec = os.path.join(legacy_dec, 'cosmic')
    if not str(args.ckpt_dir).strip():
        args.ckpt_dir = os.path.join(legacy_dec, args.head)
    args.ckpt_dir = os.path.abspath(args.ckpt_dir)
    if args.head == 'field' and os.path.normcase(args.ckpt_dir) == os.path.normcase(legacy_dec):
        args.ckpt_dir = os.path.join(legacy_dec, 'field')
        log('field 权重改写到 checkpoints/dec/field，不动现有 column best.pt')
    ckpt_norm = os.path.normcase(args.ckpt_dir)
    cosmic_norm = os.path.normcase(cosmic_dec)
    if ckpt_norm == cosmic_norm or ckpt_norm.startswith(cosmic_norm + os.sep):
        log(f'拒绝写入已归档的解码器目录 {args.ckpt_dir}')
        return 1
    gpu_ids = [int(x) for x in args.gpu_ids.split(',') if x.strip()]
    if torch.cuda.is_available() and gpu_ids:
        device = torch.device(f'cuda:{gpu_ids[0]}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
        gpu_ids = []
    rows_tr = tt.parse_split_file(os.path.join(args.split_dir, 'train.txt'))
    rows_va = tt.parse_split_file(os.path.join(args.split_dir, 'val.txt'))
    seen = set()
    paths_tr = []
    for _s, _t, j in rows_tr:
        k = os.path.normcase(os.path.abspath(j))
        if k not in seen:
            seen.add(k)
            paths_tr.append(os.path.abspath(j))
    seen = set()
    paths_va = []
    for _s, _t, j in rows_va:
        k = os.path.normcase(os.path.abspath(j))
        if k not in seen:
            seen.add(k)
            paths_va.append(os.path.abspath(j))
    if args.limit > 0:
        paths_tr = paths_tr[:args.limit]
        paths_va = paths_va[:max(1, args.limit // 5)]
    if not paths_tr:
        log('train.txt 是空的')
        return 1
    native = args.head == 'field'
    cache_dir = str(args.cache_dir).strip() or (CACHE_NATIVE if native else CACHE_DIR)
    cache_dir = os.path.abspath(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    log(f'参数图缓存 {cache_dir}')
    if native:
        ne0, h_np = tt.load_density_native(paths_tr[0])
        height = torch.as_tensor(h_np, device=device, dtype=torch.float32)
        log(f'仿真网格 {ne0.shape[0]}×{ne0.shape[1]}×{int(h_np.size)}  '
            f'h={float(h_np[0]):.0f}–{float(h_np[-1]):.0f} km')
        del ne0
    else:
        height = height_axis(N_HEIGHT, HEIGHT_MIN_KM, HEIGHT_MAX_KM, device=device)
    dec = ProfileDecoder(
        hidden=args.hidden,
        depth=args.depth,
        head=args.head,
        n_height=int(height.numel()),
        field_width=args.field_width,
        lift_hidden=args.lift_hidden,
    ).to(device)
    dec.bind_height(height)
    step = DecStep(dec, height, noise_sigma=args.param_noise, noise_corr=args.param_noise_corr).to(device)
    if device.type == 'cuda' and len(gpu_ids) > 1:
        step = nn.DataParallel(step, device_ids=gpu_ids)
        peer = torch.cuda.can_device_access_peer(gpu_ids[0], gpu_ids[1])
        where = f'cuda:{",".join(str(g) for g in gpu_ids)}  NVLink {"开" if peer else "关"}'
    else:
        where = str(device)
    log(f'训练体 {len(paths_tr)}  验证体 {len(paths_va)}  列/体 {args.cols_per_vol}  '
        f'批 {args.batch_size}  设备 {where}')
    if args.head == 'field':
        log(f'解码器 field  5→{args.lift_hidden} 再 DPT width={args.field_width}  Z={int(height.numel())}  写出 {args.ckpt_dir}')
        log(f'参数图扰动 σ={args.param_noise:g}×scale  斑块 {args.param_noise_corr:g}  验证不扰动')
    else:
        log(f'解码器 column MLP {args.hidden}x{args.depth}  写出 {args.ckpt_dir}')
    opt = torch.optim.AdamW(dec.head_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.min_lr)
    n_workers = max(0, int(args.num_workers))
    loader_kw = dict(num_workers=n_workers, pin_memory=device.type == 'cuda')
    if n_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 2
    os.makedirs(args.ckpt_dir, exist_ok=True)
    history = os.path.join(args.ckpt_dir, 'history.csv')
    fields = ('epoch', 'lr', 'train_mse', 'val_mse', 'sec')
    best = float('inf')
    rng = torch.Generator().manual_seed(42)
    with open(history, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            tr_loader = DataLoader(
                DecVolumeSet(paths_tr, cache_dir, native=native),
                batch_size=args.batch_size, shuffle=True, collate_fn=None, **loader_kw,
            )
            perm = torch.randperm(len(paths_va), generator=rng)[:min(args.val_vols, len(paths_va))].tolist()
            va_paths = [paths_va[i] for i in perm]
            va_loader = DataLoader(
                DecVolumeSet(va_paths, cache_dir, native=native),
                batch_size=args.batch_size, shuffle=False, **loader_kw,
            )
            tr = run_epoch(step, dec, tr_loader, paths_tr, opt, height, args.cols_per_vol, device,
                           True, epoch, args.epochs, 'train', cache_dir=cache_dir)
            va = run_epoch(step, dec, va_loader, va_paths, None, height, args.cols_per_vol, device,
                           False, epoch, args.epochs, 'val', cache_dir=cache_dir)
            sched.step()
            sec = time.perf_counter() - t0
            lr = opt.param_groups[0]['lr']
            log(f'epoch {epoch}/{args.epochs}  lr {lr:.2e}  训 lnMSE {tr:.4f}  验 lnMSE {va:.4f}  {sec:.0f}s')
            writer.writerow({'epoch': epoch, 'lr': f'{lr:.6e}', 'train_mse': f'{tr:.6f}',
                             'val_mse': f'{va:.6f}', 'sec': f'{sec:.1f}'})
            f.flush()
            prefix = 'field.' if args.head == 'field' else 'column.'
            blob = {
                'dec': {k: v for k, v in dec.state_dict().items() if k.startswith(prefix)},
                'epoch': epoch, 'val_loss': va,
                'hidden': args.hidden, 'depth': args.depth,
                'head': args.head, 'n_height': int(height.numel()),
                'field_width': args.field_width, 'lift_hidden': args.lift_hidden,
            }
            torch.save(blob, os.path.join(args.ckpt_dir, 'last.pt'))
            if va < best:
                best = float(va)
                torch.save(blob, os.path.join(args.ckpt_dir, 'best.pt'))
    state = torch.load(os.path.join(args.ckpt_dir, 'best.pt'), map_location=device, weights_only=False)
    prefix = 'field.' if args.head == 'field' else 'column.'
    head_blob = {k[len(prefix):]: v for k, v in state['dec'].items() if k.startswith(prefix)}
    if args.head == 'field':
        dec.field.load_state_dict(head_blob, strict=True)
    else:
        dec.column.load_state_dict(head_blob, strict=True)
    log(f'最优 epoch {state["epoch"]}  全验证集 {len(paths_va)} 个体全列解码')
    rmse, r2 = full_eval(dec, paths_va, height, device, native=native, cache_dir=cache_dir)
    log(f'解码器上限  ln Ne RMSE {rmse:.4f}  R2 {r2:.4f}')
    with open(os.path.join(args.ckpt_dir, 'dec_val.txt'), 'w', encoding='utf-8') as fh:
        fh.write(f'volumes {len(paths_va)}\nln Ne RMSE {rmse:.4f}\nR2 {r2:.4f}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
