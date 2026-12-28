from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = HERE
ADAP_ROOT = os.path.join(PKG, 'adap')
TRAIN_DIR = ADAP_ROOT
os.environ['ADAP_HERE'] = TRAIN_DIR
if PKG not in sys.path:
    sys.path.insert(0, PKG)
if ADAP_ROOT not in sys.path:
    sys.path.insert(0, ADAP_ROOT)
sys.path.insert(0, os.path.join(PKG, 'lib'))
sys.path.insert(0, os.path.join(PKG, 'model'))

import tune as trainer
from tune import SolarTEC2Params, patch_loaded_tec2, wrap_materialize

wrap_materialize()
patch_loaded_tec2()
trainer.TEC2Params = SolarTEC2Params
from dec import HEADS, load_decoder, resolve_head_files

PARAM_UNIT = ('MHz', 'km', 'km', 'km', 'MHz')
PARAM_FMT = (3, 1, 1, 1, 3)
KIND_COSMIC = int(trainer.iono.KIND_COSMIC)
KIND_IONO = int(trainer.iono.KIND_IONO)
NE_RMSE_SCALE = 1.0e11
NE_MAPE_MIN = 1.0e10


def log(msg):
    print(msg, flush=True)


def _day_split():
    import days
    return days


def _forward(model, rays, time_v, f107, mask):
    if isinstance(model, nn.DataParallel) and int(rays.shape[0]) < len(model.device_ids):
        return model.module(rays, time_v, f107, mask)
    return model(rays, time_v, f107, mask)


def attach_gt_columns(samples, height):
    axis = np.asarray(height, dtype=np.float64)
    for s in samples:
        col = np.full(axis.size, np.nan, dtype=np.float32)
        if int(s['kind']) == KIND_IONO:
            h = np.asarray(s.get('iono_h', []), dtype=np.float64)
            ne = np.asarray(s.get('iono_ne', []), dtype=np.float64)
            ok = np.isfinite(h) & np.isfinite(ne) & (ne > 0.0)
            h, ne = h[ok], ne[ok]
            if h.size >= 2:
                order = np.argsort(h)
                hs = h[order]
                ns = ne[order]
                inside = (axis >= hs[0]) & (axis <= hs[-1])
                if int(inside.sum()) >= 2:
                    col[inside] = np.interp(axis[inside], hs, ns).astype(np.float32)
            mask = np.asarray(s.get('tp_mask', np.zeros(5, dtype=bool)))
            tp = np.asarray(s.get('tp', np.full(5, np.nan)), dtype=np.float64)
            if mask.size >= 2 and bool(mask[1]) and np.isfinite(tp[1]):
                s['gt_hm'] = np.float32(tp[1])
            else:
                s['gt_hm'] = np.float32(float(s.get('peak_hm', np.nan)))
        else:
            s['gt_hm'] = np.float32(float(s.get('peak_hm', np.nan)))
        s['gt_ne'] = col


def _cosmic_points(sample):
    z = torch.zeros(0, dtype=torch.float32)
    if int(sample['kind']) != KIND_COSMIC:
        return z, z.clone(), z.clone(), z.clone()
    lon = np.asarray(sample.get('lon', []), dtype=np.float32)
    lat = np.asarray(sample.get('lat', []), dtype=np.float32)
    h = np.asarray(sample.get('h', []), dtype=np.float32)
    ne = np.asarray(sample.get('ne', []), dtype=np.float32)
    n = int(min(lon.size, lat.size, h.size, ne.size))
    if n <= 0:
        return z, z.clone(), z.clone(), z.clone()
    lon, lat, h, ne = lon[:n], lat[:n], h[:n], ne[:n]
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(h) & np.isfinite(ne) & (ne > 0.0)
    pm = sample.get('pmask')
    if pm is not None:
        pm = np.asarray(pm).astype(bool).ravel()
        if pm.size >= n:
            ok = ok & pm[:n]
    return (
        torch.from_numpy(np.ascontiguousarray(lon[ok])),
        torch.from_numpy(np.ascontiguousarray(lat[ok])),
        torch.from_numpy(np.ascontiguousarray(h[ok])),
        torch.from_numpy(np.ascontiguousarray(ne[ok])),
    )


class ParamEdpDataset(trainer.ParamTargetDataset):

    def __getitem__(self, index):
        item = super().__getitem__(index)
        s = self.samples[index]
        item['gt_ne'] = torch.from_numpy(np.asarray(s['gt_ne'], dtype=np.float32))
        item['gt_hm'] = torch.tensor(float(s['gt_hm']), dtype=torch.float32)
        item['kind'] = torch.tensor(int(s['kind']), dtype=torch.long)
        lon, lat, h, ne = _cosmic_points(s)
        item['c_lon'] = lon
        item['c_lat'] = lat
        item['c_h'] = h
        item['c_ne'] = ne
        item['stem'] = str(s.get('stem', ''))
        return item


def collate_edp(batch):
    out = trainer.collate_param(batch)
    out['stem'] = [b['stem'] for b in batch]
    out['gt_ne'] = torch.stack([b['gt_ne'] for b in batch], 0)
    out['gt_hm'] = torch.stack([b['gt_hm'] for b in batch], 0)
    out['kind'] = torch.stack([b['kind'] for b in batch], 0)
    p_max = max(int(b['c_ne'].shape[0]) for b in batch)

    def _pad(v, n):
        if n == p_max:
            return v
        return torch.cat([v, v.new_zeros(p_max - n)])

    lons, lats, hs, nes, pmasks = [], [], [], [], []
    for b in batch:
        n = int(b['c_ne'].shape[0])
        lons.append(_pad(b['c_lon'], n))
        lats.append(_pad(b['c_lat'], n))
        hs.append(_pad(b['c_h'], n))
        nes.append(_pad(b['c_ne'], n))
        pmasks.append(torch.cat([
            torch.ones(n, dtype=torch.bool),
            torch.zeros(p_max - n, dtype=torch.bool),
        ]))
    out['c_lon'] = torch.stack(lons, 0)
    out['c_lat'] = torch.stack(lats, 0)
    out['c_h'] = torch.stack(hs, 0)
    out['c_ne'] = torch.stack(nes, 0)
    out['pmask'] = torch.stack(pmasks, 0)
    return out


def _edp_blank():
    return {
        'n_sample': 0,
        'n_pt': 0,
        'sse': 0.0,
        'sae': 0.0,
        'sum_g': 0.0,
        'sum_g2': 0.0,
        'mape_sum': 0.0,
        'mape_n': 0,
        'ln_sse': 0.0,
        'ln_n': 0,
    }


def _edp_add(st, pred, gt):
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(g) & (p >= 0.0) & (g > 0.0)
    p, g = p[ok], g[ok]
    if p.size == 0:
        return
    err = p - g
    st['n_sample'] += 1
    st['n_pt'] += int(p.size)
    st['sse'] += float(np.dot(err, err))
    st['sae'] += float(np.abs(err).sum())
    st['sum_g'] += float(g.sum())
    st['sum_g2'] += float(np.dot(g, g))
    mape_ok = g >= NE_MAPE_MIN
    if mape_ok.any():
        st['mape_sum'] += float((np.abs(err[mape_ok]) / g[mape_ok]).sum())
        st['mape_n'] += int(mape_ok.sum())
    ln_ok = (p > 0.0) & (g > 0.0)
    if ln_ok.any():
        dln = np.log(p[ln_ok]) - np.log(g[ln_ok])
        st['ln_sse'] += float(np.dot(dln, dln))
        st['ln_n'] += int(dln.size)


def _edp_finish(st):
    n = int(st['n_pt'])
    if n < 5:
        return None
    rmse = (st['sse'] / n) ** 0.5 / NE_RMSE_SCALE
    mae = (st['sae'] / n) / NE_RMSE_SCALE
    mean_g = st['sum_g'] / n
    ss_tot = st['sum_g2'] - n * mean_g * mean_g
    r2 = 1.0 - st['sse'] / ss_tot if ss_tot >= 1e-12 else float('nan')
    mape = st['mape_sum'] / st['mape_n'] * 100.0 if st['mape_n'] >= 5 else float('nan')
    ln_rmse = (st['ln_sse'] / st['ln_n']) ** 0.5 if st['ln_n'] >= 5 else float('nan')
    return {
        'n_sample': int(st['n_sample']),
        'n_pt': n,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2': r2,
        'ln_rmse': ln_rmse,
    }


def edp_heads_for_eval(dec_path: str, explicit: str = '') -> list[str]:
    if str(explicit).strip():
        h = str(explicit).strip().lower()
        if h in HEADS:
            return [h]
    col, field = resolve_head_files(dec_path)
    heads: list[str] = []
    if col:
        heads.append('column')
    if field:
        heads.append('field')
    return heads or ['column']


def _edp_block(ckpt: str, dec_path: str, head: str, iono_rec, cosmic_rec, limit: int) -> list[str]:
    lines = [f'dec_head {head}', f'dec {dec_path}', f'ckpt {ckpt}']
    if limit > 0:
        lines.append(f'limit {limit}')
    lines.extend([
        _edp_line('垂测 F峰以下', iono_rec),
        _edp_line('COSMIC 三维切点', cosmic_rec),
    ])
    return lines


def write_edp_bundle(
    edp_out: str,
    ckpt: str,
    dec_path: str,
    limit: int,
    edp_by_head: dict[str, tuple],
) -> None:
    if not edp_out or not edp_by_head:
        return
    out_dir = os.path.dirname(os.path.abspath(edp_out)) or HERE
    base = os.path.splitext(os.path.basename(edp_out))[0]
    combined: list[str] = [f'ckpt {ckpt}', f'dec {dec_path}']
    if limit > 0:
        combined.append(f'limit {limit}')
    first = True
    for head, (iono_rec, cosmic_rec) in edp_by_head.items():
        block = _edp_block(ckpt, dec_path, head, iono_rec, cosmic_rec, limit)
        per_path = os.path.join(out_dir, f'{base}_{head}.txt')
        with open(per_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(block) + '\n')
        log(f'写入 {per_path}')
        if not first:
            combined.append('')
        first = False
        combined.append(f'=== dec_head {head} ===')
        combined.extend(block[-2:])
    with open(edp_out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(combined) + '\n')
    log(f'写入 {edp_out}')


def _edp_line(title, rec):
    if rec is None:
        return f'{title}  没有可用点'
    return (
        f'{title}  RMSE {rec["rmse"]:.3f} (10^11 el/m3)'
        f'  MAE {rec["mae"]:.3f}'
        f'  MAPE {rec["mape"]:.1f}%'
        f'  R2 {rec["r2"]:.3f}'
        f'  lnNe_RMSE {rec["ln_rmse"]:.3f}'
        f'  n={rec["n_sample"]}/{rec["n_pt"]}'
    )


def evaluate(model, loader, device, amp_dtype, dec=None, height_np=None, edp_heads=None):
    raw = model.module if isinstance(model, nn.DataParallel) else model
    raw.eval()
    sse = [0.0] * 5
    sae = [0.0] * 5
    count = [0] * 5
    sum_loss = 0.0
    n_batch = 0
    edp_heads = list(edp_heads or [])
    edp_by_head = {h: (_edp_blank(), _edp_blank()) for h in edp_heads}
    height_np = None if height_np is None else np.asarray(height_np, dtype=np.float64)
    autocast = trainer.iono.autocast_ctx
    bar = tqdm(
        loader, total=len(loader), leave=True, file=sys.stderr, mininterval=0.2,
        ascii=' #', dynamic_ncols=True,
        bar_format='{desc}  |{bar:8}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
        desc='test ',
    )
    for batch in bar:
        rays = batch['rays'].to(device, non_blocking=True)
        time_v = batch['time'].to(device, non_blocking=True)
        f107 = batch['f107'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        tp = batch['tp'].to(device, non_blocking=True)
        tp_mask = batch['tp_mask'].to(device, non_blocking=True)
        peak_lon = batch['peak_lon'].to(device, non_blocking=True)
        peak_lat = batch['peak_lat'].to(device, non_blocking=True)
        with torch.no_grad():
            with autocast(device, amp_dtype):
                params = _forward(model, rays, time_v, f107, mask)
            params = params.float()
            anchor, _mae = trainer.param_anchor_loss(params, peak_lon, peak_lat, tp, tp_mask)
            loss = anchor + trainer.LAMBDA_SMOOTH * trainer.smooth_loss(params)
            for p in range(5):
                keep = tp_mask[:, p]
                if not bool(keep.any()):
                    continue
                pred_p = trainer.sample_map(params[:, p], peak_lon, peak_lat)
                err = pred_p[keep] - tp[keep, p]
                sse[p] += float(err.pow(2).sum())
                sae[p] += float(err.abs().sum())
                count[p] += int(keep.sum())
            if dec is not None and height_np is not None and edp_heads:
                kinds = batch['kind']
                n_grid = int(params.shape[-1])
                iono_ii = torch.where(kinds == KIND_IONO)[0].to(device=params.device)
                cosmic_ii = torch.where(kinds == KIND_COSMIC)[0]
                cosmic_dev = cosmic_ii.to(device=params.device) if int(cosmic_ii.numel()) > 0 else None
                for hname in edp_heads:
                    dec.set_head(hname)
                    edp_iono, edp_cosmic = edp_by_head[hname]
                    if int(iono_ii.numel()) > 0:
                        ln = dec.decode_points(
                            params, iono_ii, peak_lon[iono_ii], peak_lat[iono_ii], n_grid,
                        )
                        ne_hat = ln.float().exp().cpu().numpy()
                        gt_ne = batch['gt_ne'].numpy()
                        gt_hm = batch['gt_hm'].numpy()
                        for j, i in enumerate(iono_ii.tolist()):
                            gt = gt_ne[i]
                            pred = ne_hat[j]
                            hm = float(gt_hm[i])
                            if not np.isfinite(hm):
                                continue
                            valid = np.isfinite(gt) & (gt > 0.0) & (height_np <= hm)
                            _edp_add(edp_iono, pred[valid], gt[valid])
                    if cosmic_dev is not None and int(cosmic_dev.numel()) > 0:
                        vol = dec.decode_volume(params[cosmic_dev])
                        pmask = batch['pmask']
                        for j, i in enumerate(cosmic_ii.tolist()):
                            m = pmask[i]
                            if not bool(m.any()):
                                continue
                            est = trainer.iono.sample_volume(
                                vol[j],
                                batch['c_lon'][i, m].to(device=vol.device, dtype=vol.dtype),
                                batch['c_lat'][i, m].to(device=vol.device, dtype=vol.dtype),
                                batch['c_h'][i, m].to(device=vol.device, dtype=vol.dtype),
                            )
                            _edp_add(
                                edp_cosmic,
                                est.float().cpu().numpy(),
                                batch['c_ne'][i, m].numpy(),
                            )
        sum_loss += float(loss.detach())
        n_batch += 1
        parts = []
        for p in range(5):
            if count[p] == 0:
                continue
            rmse = (sse[p] / count[p]) ** 0.5
            parts.append(f'{trainer.PARAM_NAME[p]} {rmse:.{PARAM_FMT[p]}f}')
        if parts:
            bar.set_description_str('test  ' + '  '.join(parts), refresh=False)
    bar.close()
    mae = [(sae[p] / count[p] if count[p] else float('nan')) for p in range(5)]
    rmse = [((sse[p] / count[p]) ** 0.5 if count[p] else float('nan')) for p in range(5)]
    loss_mean = sum_loss / n_batch if n_batch else float('nan')
    finished = {
        h: (_edp_finish(iono), _edp_finish(cosmic))
        for h, (iono, cosmic) in edp_by_head.items()
    }
    return mae, rmse, count, loss_mean, finished


def main(argv=None):
    p = argparse.ArgumentParser(description='在按天留出的测试集上计算五参数和剖面 Ne 精度')
    p.add_argument('--split-dir', default=os.path.join(ADAP_ROOT, 'split'))
    p.add_argument('--ckpt', default=os.path.join(TRAIN_DIR, 'checkpoints', 'best.pt'))
    p.add_argument('--dec', default=os.path.join(trainer.PKG, 'train', 'checkpoints', 'dec', 'column', 'best.pt'))
    p.add_argument('--dec-head', default='column', choices=('column', 'field'))
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--gpu-ids', default='0')
    p.add_argument('--fp32', action='store_true', help='强制 FP32。1080 Ti 会自动走 FP32')
    p.add_argument('--limit', type=int, default=0, help='只测前 N 条，0 表示全量')
    p.add_argument('--skip-edp', action='store_true', help='只报五参数，不接解码器')
    p.add_argument('--result', default=os.path.join(ADAP_ROOT, 'result.txt'))
    p.add_argument('--edp-out', default=os.path.join(ADAP_ROOT, 'edp.txt'))
    p.add_argument('--force', action='store_true', help='已有全量结果时仍重跑')
    args = p.parse_args(argv)
    if (
        not args.force
        and args.limit <= 0
        and os.path.isfile(args.result)
        and (args.skip_edp or os.path.isfile(args.edp_out))
    ):
        with open(args.result, encoding='utf-8') as f:
            old = f.read()
        edp_old = ''
        if not args.skip_edp:
            with open(args.edp_out, encoding='utf-8') as f:
                edp_old = f.read()
        same_ckpt = os.path.normcase(os.path.abspath(args.ckpt)) in os.path.normcase(old)
        split_abs = os.path.normcase(os.path.abspath(args.split_dir))
        same_split = ('split ' not in old) or (split_abs in os.path.normcase(old))
        full = 'limit ' not in old and 'limit ' not in edp_old
        if same_ckpt and same_split and full and 'RMSE' in old:
            log(f'已有全量结果，跳过重跑: {args.result}')
            log(old.rstrip())
            if edp_old:
                log(edp_old.rstrip())
            return 0
    test_path = os.path.join(args.split_dir, 'test.txt')
    if not os.path.isfile(test_path):
        log(f'没有测试名单: {test_path}')
        return 1
    if not os.path.isfile(args.ckpt):
        log(f'还没有微调权重: {args.ckpt}')
        return 1
    gpu_ids = [int(x) for x in args.gpu_ids.split(',') if x.strip()]
    if torch.cuda.is_available() and gpu_ids:
        device = torch.device(f'cuda:{gpu_ids[0]}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
        gpu_ids = []
    day_split = _day_split()
    rows, meta = day_split.read_list(test_path)
    if not rows:
        log(f'测试名单是空的: {test_path}')
        return 1
    if args.limit > 0:
        rows = rows[: args.limit]
    samples = day_split.materialize(rows, meta, desc='测试样本')
    if not samples:
        log('测试样本没有读出来')
        return 1
    height = trainer.height_axis(trainer.N_HEIGHT, trainer.HEIGHT_MIN_KM, trainer.HEIGHT_MAX_KM)
    trainer.attach_param_targets(samples, height)
    attach_gt_columns(samples, height.detach().cpu().numpy() if torch.is_tensor(height) else height)
    height_np = np.asarray(height.detach().cpu().numpy() if torch.is_tensor(height) else height, dtype=np.float64)
    height_t = torch.as_tensor(height_np, device=device, dtype=torch.float32)
    link = trainer.TEC2Params().to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    link.load_state_dict(state['link'])
    if device.type == 'cuda' and len(gpu_ids) > 1:
        link = nn.DataParallel(link, device_ids=gpu_ids)
    use_fp32 = bool(args.fp32) or device.type != 'cuda'
    if device.type == 'cuda' and not use_fp32:
        major, _minor = torch.cuda.get_device_capability(device)
        use_fp32 = major < 7
    if use_fp32:
        amp_dtype = None
        log(f'测试 {len(samples)} 条 / {len({row.day for row in rows})} 天  {device}  FP32')
    else:
        amp_dtype, _scaler = trainer.iono.resolve_amp(device, True)
        log(f'测试 {len(samples)} 条 / {len({row.day for row in rows})} 天  {device}  {amp_dtype}')
    dec = None
    edp_heads: list[str] = []
    if not args.skip_edp:
        if not os.path.isfile(args.dec):
            log(f'没有剖面解码器: {args.dec}，只报五参数')
        else:
            dec = load_decoder(args.dec, device, height_t, head='')
            edp_heads = edp_heads_for_eval(args.dec, args.dec_head)
            log(f'解码器 {args.dec}  剖面头 {",".join(edp_heads)}')
    loader = DataLoader(
        ParamEdpDataset(samples), batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_edp,
    )
    mae, rmse, count, loss_mean, edp_by_head = evaluate(
        link, loader, device, amp_dtype, dec=dec, height_np=height_np, edp_heads=edp_heads,
    )
    lines = [
        f'loss {loss_mean:.6f}',
        f'ckpt {args.ckpt}',
        f'split {os.path.abspath(args.split_dir)}',
    ]
    if args.limit > 0:
        lines.append(f'limit {args.limit}')
    for p_i, name in enumerate(trainer.PARAM_NAME):
        if count[p_i] == 0:
            text = f'{name} 没有可用锚'
        else:
            text = (
                f'{name}  MAE {mae[p_i]:.{PARAM_FMT[p_i]}f} {PARAM_UNIT[p_i]}'
                f'  RMSE {rmse[p_i]:.{PARAM_FMT[p_i]}f} {PARAM_UNIT[p_i]}  n={count[p_i]}'
            )
        lines.append(text)
        log(text)
    log(f'loss {loss_mean:.6f}')
    if args.result:
        with open(args.result, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        log(f'写入 {args.result}')
    if dec is not None and edp_by_head:
        for head, (iono_edp, cosmic_edp) in edp_by_head.items():
            log(f'--- dec_head {head} ---')
            for line in (
                _edp_line('垂测 F峰以下', iono_edp),
                _edp_line('COSMIC 三维切点', cosmic_edp),
            ):
                log(line)
        write_edp_bundle(args.edp_out, args.ckpt, args.dec, args.limit, edp_by_head)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
