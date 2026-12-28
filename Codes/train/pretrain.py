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
import warnings
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dec import load_decoder
from grid import HEIGHT_MAX_KM, HEIGHT_MIN_KM, N_HEIGHT, N_NODES
from param import PARAM_SCALE, encode, height_axis
from trans import TEC2Params

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
warnings.filterwarnings(
    'ignore',
    message='PyTorch is not compiled with NCCL support',
    category=UserWarning,
)

LOCAL_RAYS = os.path.join(HERE, 'cache', 'rays')
NE_CACHE = os.path.join(HERE, 'cache', 'ne')

import sim as tt


def _rel_npy(src):
    rel = os.path.relpath(os.path.abspath(src), ROOT)
    return rel.replace(':', '').replace('\\', '__').replace('/', '__') + '.npy'


def _ray_file(tec_path):
    name = _rel_npy(tec_path)
    return os.path.join(LOCAL_RAYS, name)


def load_rays(tec_path):
    path = _ray_file(tec_path)
    if os.path.isfile(path):
        return np.load(path)
    rays = tt.rays_from_tec(tec_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.{os.getpid()}.tmp.npy'
    np.save(tmp, np.ascontiguousarray(rays))
    os.replace(tmp, path)
    return rays


def load_ne(tec_path, json_path):
    path = os.path.join(NE_CACHE, _rel_npy(tec_path))
    if os.path.isfile(path):
        return np.load(path)
    ne = np.ascontiguousarray(tt.density_for_tec(json_path, tec_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.{os.getpid()}.tmp.npy'
    np.save(tmp, ne)
    os.replace(tmp, path)
    return ne


class LinkSet(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        stem, tec_path, json_path = self.rows[idx]
        rays = np.ascontiguousarray(load_rays(tec_path))
        ne = load_ne(tec_path, json_path)
        n = int(rays.shape[0])
        return {
            'rays': torch.from_numpy(rays),
            'time': torch.from_numpy(tt.timestamp_to_time(stem)),
            'f107': torch.from_numpy(tt.timestamp_to_f107(stem)),
            'mask': torch.ones(n, dtype=torch.bool),
            'ne': torch.from_numpy(ne),
        }


def collate_link(batch):
    n_max = max(int(b['rays'].shape[0]) for b in batch)
    feat = int(batch[0]['rays'].shape[-1]) if n_max else 9
    rays, masks = [], []
    for b in batch:
        r, m = b['rays'], b['mask']
        n = int(r.shape[0])
        pad = n_max - n
        if pad:
            rays.append(torch.cat([r, r.new_zeros((pad, feat))], 0) if n else r.new_zeros((n_max, feat)))
            masks.append(torch.cat([m, m.new_zeros(pad)], 0) if n else m.new_zeros(n_max))
        else:
            rays.append(r)
            masks.append(m)
    return {
        'rays': torch.stack(rays, 0),
        'time': torch.stack([b['time'] for b in batch], 0),
        'f107': torch.stack([b['f107'] for b in batch], 0),
        'mask': torch.stack(masks, 0),
        'ne': torch.stack([b['ne'] for b in batch], 0),
    }

warnings.filterwarnings(
    'ignore',
    message='PyTorch is not compiled with NCCL support',
    category=UserWarning,
)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
import sys as _sys
_PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PKG not in _sys.path:
    _sys.path.insert(0, _PKG)
from paths import DATA as ROOT

LOG_EPS = 1e-12


def log(msg):
    print(msg, flush=True)


def _r2(sum_gt, sum_gt2, sum_err2, n_vox):
    if n_vox <= 0:
        return float('nan')
    mean = sum_gt / n_vox
    ss_tot = sum_gt2 - n_vox * mean * mean
    if ss_tot <= 1e-12:
        return float('nan')
    return float(1.0 - sum_err2 / ss_tot)


def smooth_maps(norm: torch.Tensor) -> torch.Tensor:
    dx = norm[:, :, 1:, :] - norm[:, :, :-1, :]
    dy = norm[:, :, :, 1:] - norm[:, :, :, :-1]
    return dx.pow(2).mean() + dy.pow(2).mean()


def param_loss(pred, gt, scale, lambda_smooth):
    err = (pred - gt) / scale
    mae = err.abs().mean()
    rmse = torch.sqrt(err.pow(2).mean().clamp(min=0.0))
    sm = smooth_maps(pred / scale)
    return mae + rmse + lambda_smooth * sm


def _fp32(device_type: str):
    try:
        return torch.amp.autocast(device_type=device_type, enabled=False)
    except (TypeError, ValueError):
        return nullcontext()


class SplitStep(nn.Module):

    def __init__(self, link, dec, height):
        super().__init__()
        self.link = link
        self.dec = dec
        self.register_buffer('height', height)

    def forward(self, rays, time, f107, mask, ne, ii, jj):
        pred = self.link(rays, time, f107, mask).float()


        with _fp32(pred.device.type):
            with torch.no_grad():
                target = encode(ne.float(), self.height)
            ln_nodes = self.dec.decode_nodes(pred, ii, jj)
        return pred, target, ln_nodes


def _apply_step(link, optimizer, scaler, pending, accum_steps):
    if pending != accum_steps:
        factor = accum_steps / pending
        if scaler is not None:
            scaler.unscale_(optimizer)
        for p in link.parameters():
            if p.grad is not None:
                p.grad.mul_(factor)
        torch.nn.utils.clip_grad_norm_(link.parameters(), 1.0)
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
    elif scaler is None:
        torch.nn.utils.clip_grad_norm_(link.parameters(), 1.0)
        optimizer.step()
    else:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(link.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)


def run_epoch(step, link, loader, optimizer, device, scale, train, epoch, n_epochs,
              lambda_vol, lambda_smooth, amp_dtype, scaler, vol_cols, accum_steps):
    step.train(train)
    total = torch.zeros(2, device=device)
    sum_gt = torch.zeros((), device=device, dtype=torch.float64)
    sum_gt2 = torch.zeros((), device=device, dtype=torch.float64)
    sum_err2 = torch.zeros((), device=device, dtype=torch.float64)
    sum_fo = 0.0
    sum_hm = 0.0
    n_vox = 0
    n = 0
    phase = 'train' if train else 'val'
    bar = tqdm(
        loader, total=len(loader), leave=True, file=sys.stderr, mininterval=0.2,
        ascii=' #', dynamic_ncols=True,
        bar_format='{desc}  |{bar:8}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
        desc=f'{phase:<5} {epoch:02d}/{n_epochs}',
    )
    autocast = tt.autocast_ctx
    pending = 0
    accum_steps = max(1, int(accum_steps))
    if train:
        optimizer.zero_grad(set_to_none=True)
    for batch in bar:
        rays = batch['rays'].to(device, non_blocking=True)
        time_v = batch['time'].to(device, non_blocking=True)
        f107 = batch['f107'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        ne = batch['ne'].to(device, non_blocking=True)
        b = int(ne.shape[0])
        ii = torch.randint(0, N_NODES, (b, vol_cols), device=device)
        jj = torch.randint(0, N_NODES, (b, vol_cols), device=device)
        with torch.set_grad_enabled(train):
            with autocast(device, amp_dtype):
                if isinstance(step, nn.DataParallel) and b < len(step.device_ids):
                    pred_f, target, ln_nodes = step.module(rays, time_v, f107, mask, ne, ii, jj)
                else:
                    pred_f, target, ln_nodes = step(rays, time_v, f107, mask, ne, ii, jj)
            p_loss = param_loss(pred_f, target, scale, lambda_smooth)
            b_idx = torch.arange(b, device=device).unsqueeze(1)
            ln_gt_nodes = torch.log(ne[b_idx, ii, jj, :].clamp(min=LOG_EPS))
            v_loss = (ln_nodes - ln_gt_nodes).pow(2).mean()
            loss = p_loss + lambda_vol * v_loss
            if train:
                pending += 1
                scaled = loss / accum_steps
                if scaler is None:
                    scaled.backward()
                else:
                    scaler.scale(scaled).backward()
                if pending == accum_steps or n + 1 == len(loader):
                    _apply_step(link, optimizer, scaler, pending, accum_steps)
                    pending = 0
        with torch.no_grad():
            gt64 = ln_gt_nodes.detach().double()
            err64 = ln_nodes.detach().double() - gt64
            n_vox += int(gt64.numel())
            sum_gt += gt64.sum()
            sum_gt2 += gt64.square().sum()
            sum_err2 += err64.square().sum()
            sum_fo += float((pred_f[:, 0] - target[:, 0]).abs().mean())
            sum_hm += float((pred_f[:, 1] - target[:, 1]).abs().mean())
        total += torch.stack([p_loss.detach(), v_loss.detach()])
        n += 1
        if n % 10 == 0 or n == len(loader):
            bar.set_description_str(
                f'{phase:<5} {epoch:02d}/{n_epochs}  参数 {float(total[0] / n):.4f}  '
                f'体 {float(total[1] / n):.4f}  fo {sum_fo / n:.3f}  hm {sum_hm / n:.1f}',
                refresh=False,
            )
    bar.close()
    if n == 0:
        nan = float('nan')
        return {'loss': nan, 'param': nan, 'vol': nan, 'r2': nan, 'fo': nan, 'hm': nan}
    param_m, vol_m = (total / n).tolist()
    return {
        'loss': param_m + lambda_vol * vol_m,
        'param': param_m,
        'vol': vol_m,
        'r2': _r2(sum_gt.item(), sum_gt2.item(), sum_err2.item(), n_vox),
        'fo': sum_fo / n,
        'hm': sum_hm / n,
    }


def save_link(path, link, epoch, val_loss, optimizer=None, scheduler=None, scaler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {'link': link.state_dict(), 'epoch': int(epoch), 'val_loss': float(val_loss)}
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


def _align_schedule(opt, sched, resume_epoch, saved):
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


def main(argv=None):
    p = argparse.ArgumentParser(description='训练 TEC 到五张参数图')
    p.add_argument('--split-dir', default=os.path.join(ROOT, 'Train', 'Split'))
    p.add_argument('--init', default=None)
    p.add_argument('--ckpt-dir', default=os.path.join(HERE, 'checkpoints', 'link'))
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument(
        '--resume-epoch', type=int, default=0,
        help='已完成的轮数。接着从下一轮训，读 checkpoints/link/last.pt。0 表示从头或 --init',
    )
    p.add_argument('--batch-size', type=int, default=8, help='双卡各一半。100³ 头在每卡 16 条时会炸 16GB')
    p.add_argument('--accum-steps', type=int, default=4, help='梯度累 4 步再更新，和批大小 8 合起来等效批大小 32')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--min-lr', type=float, default=1e-6)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--lambda-vol', type=float, default=1.0)
    p.add_argument('--lambda-smooth', type=float, default=0.05)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--gpu-ids', default='0,1')
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--dec', default=os.path.join(HERE, 'checkpoints', 'dec', 'column', 'best.pt'))
    p.add_argument('--dec-head', default='column', choices=('', 'column', 'field'), help='发布默认 column')
    p.add_argument('--vol-cols', type=int, default=1000)
    args = p.parse_args(argv)
    if args.resume_epoch < 0:
        log('--resume-epoch 不能是负数')
        return 1
    last_path = os.path.join(args.ckpt_dir, 'last.pt')
    best_path = os.path.join(args.ckpt_dir, 'best.pt')
    if not args.resume_epoch and (os.path.isfile(last_path) or os.path.isfile(best_path)):
        log(
            f'{args.ckpt_dir} 里已有权重。接着预训练请加 --resume-epoch 10。'
            '从头请先把 last.pt、best.pt 和 history.csv 挪走'
        )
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
            row for row in _history_rows(os.path.join(args.ckpt_dir, 'history.csv'))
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
    gpu_ids = [int(x) for x in args.gpu_ids.split(',') if x.strip()]
    if torch.cuda.is_available() and gpu_ids:
        device = torch.device(f'cuda:{gpu_ids[0]}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
        gpu_ids = []
    link = TEC2Params().to(device)
    if resume_state is not None:
        link.load_state_dict(resume_state['link'])
    elif args.init:
        state = torch.load(args.init, map_location=device, weights_only=False)
        link.load_state_dict(state['link'])
        log(f'继续 {args.init}  epoch {state.get("epoch")}')
    height = height_axis(N_HEIGHT, HEIGHT_MIN_KM, HEIGHT_MAX_KM, device=device)
    if not os.path.isfile(args.dec):
        log(f'先训练剖面解码器，找不到 {args.dec}')
        return 1
    dec = load_decoder(args.dec, device, height, head=args.dec_head)
    log(f'剖面解码器 {args.dec}  head={dec.head}  上限见 dec_val.txt')
    step = SplitStep(link, dec, height)
    if device.type == 'cuda' and len(gpu_ids) > 1:
        step = nn.DataParallel(step, device_ids=gpu_ids)
        peer = torch.cuda.can_device_access_peer(gpu_ids[0], gpu_ids[1])
        cards = ','.join(f'cuda:{i}' for i in gpu_ids)
        where = f'{cards}  NVLink {"开" if peer else "关"}'
    else:
        where = str(device)
    rows_tr = tt.parse_split_file(os.path.join(args.split_dir, 'train.txt'))
    rows_va = tt.parse_split_file(os.path.join(args.split_dir, 'val.txt'))
    if args.limit > 0:
        rows_tr = rows_tr[:args.limit]
        rows_va = rows_va[:max(1, args.limit // 5)]
    if not rows_tr:
        log('train.txt 为空')
        return 1
    log(
        f'训练 {len(rows_tr)}  验证 {len(rows_va)}  '
        f'批 {args.batch_size}  累积 {args.accum_steps}  '
        f'等效批 {args.batch_size * args.accum_steps}  设备 {where}'
    )
    log('参数图 100×100×5：foF2、hmF2、B0、H0、foE。两张卡各做一半')
    n_workers = max(0, int(args.num_workers))
    loader_kw = dict(
        batch_size=args.batch_size, num_workers=n_workers,
        collate_fn=collate_link, pin_memory=device.type == 'cuda',
    )
    if n_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 2
    train_loader = DataLoader(LinkSet(rows_tr), shuffle=True, **loader_kw)
    val_loader = DataLoader(LinkSet(rows_va), shuffle=False, **loader_kw) if rows_va else None
    amp_dtype, scaler = tt.resolve_amp(device, device.type == 'cuda')
    log(f'半精度 {amp_dtype}' if amp_dtype is not None else '半精度 关')
    opt = torch.optim.AdamW(link.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.min_lr)
    if args.resume_epoch:
        fresh_momentum = _align_schedule(opt, sched, args.resume_epoch, resume_state)
        if scaler is not None and resume_state is not None and 'scaler' in resume_state:
            scaler.load_state_dict(resume_state['scaler'])
        lr_now = opt.param_groups[0]['lr']
        if fresh_momentum:
            log(f'学习率 {lr_now:.2e}。这份权重没有优化器状态，动量从零开始，学习率按已完成的轮数对齐')
        else:
            log(f'学习率 {lr_now:.2e}，优化器状态已恢复')
    scale = torch.tensor(PARAM_SCALE, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    history = os.path.join(args.ckpt_dir, 'history.csv')
    fields = (
        'epoch', 'lr', 'train_loss', 'train_param', 'train_vol', 'train_r2', 'train_fo', 'train_hm',
        'val_loss', 'val_param', 'val_vol', 'val_r2', 'val_fo', 'val_hm', 'sec',
    )
    log(f'权重 {args.ckpt_dir}')
    with open(history, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in kept_rows:
            writer.writerow(row)
        f.flush()
        for epoch in range(args.resume_epoch + 1, args.epochs + 1):
            t0 = time.perf_counter()
            tr = run_epoch(
                step, link, train_loader, opt, device, scale, True, epoch, args.epochs,
                args.lambda_vol, args.lambda_smooth, amp_dtype, scaler, args.vol_cols,
                args.accum_steps,
            )
            va = tr if val_loader is None else run_epoch(
                step, link, val_loader, None, device, scale, False, epoch, args.epochs,
                args.lambda_vol, args.lambda_smooth, amp_dtype, None, args.vol_cols, 1,
            )
            sched.step()
            sec = time.perf_counter() - t0
            lr = opt.param_groups[0]['lr']
            log(
                f'epoch {epoch}/{args.epochs}  lr {lr:.2e}  '
                f'训 参数 {tr["param"]:.4f} 体 {tr["vol"]:.4f} R2 {tr["r2"]:.4f}  '
                f'验 参数 {va["param"]:.4f} 体 {va["vol"]:.4f} R2 {va["r2"]:.4f}  '
                f'fo {va["fo"]:.3f} hm {va["hm"]:.1f}  {sec:.0f}s'
            )
            writer.writerow({
                'epoch': epoch, 'lr': f'{lr:.6e}',
                'train_loss': f'{tr["loss"]:.6f}', 'train_param': f'{tr["param"]:.6f}',
                'train_vol': f'{tr["vol"]:.6f}', 'train_r2': f'{tr["r2"]:.6f}',
                'train_fo': f'{tr["fo"]:.6f}', 'train_hm': f'{tr["hm"]:.6f}',
                'val_loss': f'{va["loss"]:.6f}', 'val_param': f'{va["param"]:.6f}',
                'val_vol': f'{va["vol"]:.6f}', 'val_r2': f'{va["r2"]:.6f}',
                'val_fo': f'{va["fo"]:.6f}', 'val_hm': f'{va["hm"]:.6f}',
                'sec': f'{sec:.1f}',
            })
            f.flush()
            save_link(last_path, link, epoch, va['loss'], opt, sched, scaler)
            score = va['loss']
            if score < best:
                best = float(score)
                stale = 0
                save_link(best_path, link, epoch, score, opt, sched, scaler)
            else:
                stale += 1
                if stale >= args.patience:
                    log(f'验证损失连续 {args.patience} 轮没有下降，停止')
                    break
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
