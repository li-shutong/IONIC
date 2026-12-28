from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
LIB = os.path.join(PKG, 'lib')
for _p in (LIB, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from grid import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, N_HEIGHT, N_NODES, X_MAX_KM, Y_MAX_KM, Z_MAX_KM
from layers import Block, FourierEncode, VoxelFusionBlock
from param import PARAM_SCALE

class DPT3DHead(nn.Module):

    def __init__(
        self,
        dim_in: int,
        query_grid: int = 10,
        out_grid: int = 50,
        features: List[int] = None,
        output_dim: int = 1,
        upsample_sizes: Tuple[int, ...] = (25, 50),
    ) -> None:
        super().__init__()
        if features is None:
            features = [128, 64]
        if len(features) != len(upsample_sizes):
            raise ValueError("features and upsample_sizes must have the same length")

        self.dim_in = dim_in
        self.query_grid = query_grid
        self.out_grid = out_grid
        self.upsample_sizes = tuple(upsample_sizes)

        in_channels = [dim_in] + list(features[:-1])
        self.refinenets = nn.ModuleList(
            [
                FeatureFusionBlock3D(in_ch=in_ch, out_ch=out_ch)
                for in_ch, out_ch in zip(in_channels, features)
            ]
        )
        self.output_conv = nn.Conv3d(features[-1], output_dim, kernel_size=1, stride=1, padding=0)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.constant_(self.output_conv.bias, 25.0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        for size, refinenet in zip(self.upsample_sizes, self.refinenets):
            if isinstance(size, int):
                size = (size, size, size)
            feat = F.interpolate(
                feat,
                size=tuple(int(v) for v in size),
                mode="trilinear",
                align_corners=True,
            )
            feat = refinenet(feat)

        out = self.output_conv(feat)
        return out.squeeze(1)


class ResidualConvUnit3D(nn.Module):

    def __init__(self, features: int):
        super().__init__()
        groups = 8 if features % 8 == 0 else 1
        self.conv1 = nn.Conv3d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv3d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=features)
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=features)
        self.activation = nn.GELU()

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.conv2(out)
        out = self.norm2(out)
        return out + x


class FeatureFusionBlock3D(nn.Module):

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.out_conv = nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.res = ResidualConvUnit3D(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.out_conv(x))

OUT_GRID = (N_NODES, N_NODES, N_HEIGHT)
QUERY_GRID = 10
LOG_NE_CLAMP = 40.0

F107_MIN = 65.0
F107_MAX = 280.0


class RayEncoder(nn.Module):

    def __init__(self, embed_dim: int = 256, num_freqs: int = 6):
        super().__init__()
        self.embed_dim = embed_dim
        self.xyz_fourier = FourierEncode(in_dim=6, num_freqs=num_freqs, include_input=True)
        geo_dim = self.xyz_fourier.out_dim + 4

        self.geo_mlp = nn.Sequential(
            nn.Linear(geo_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.tec_mlp = nn.Sequential(
            nn.Linear(1, embed_dim // 4),
            nn.LayerNorm(embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        extents = torch.tensor(
            [X_MAX_KM, Y_MAX_KM, Z_MAX_KM, X_MAX_KM, Y_MAX_KM, Z_MAX_KM],
            dtype=torch.float32,
        )
        self.register_buffer("xyz_extent", extents, persistent=False)

    def forward(self, rays: Tensor) -> Tensor:
        xyz = (rays[..., :6] / self.xyz_extent.clamp(min=1e-6) * 2.0 - 1.0).clamp(-1.0, 1.0)
        az = rays[..., 6]
        zen = rays[..., 7]
        ang = torch.stack(
            [torch.sin(az), torch.cos(az), torch.sin(zen), torch.cos(zen)], dim=-1
        )
        geo = torch.cat([self.xyz_fourier(xyz), ang], dim=-1)
        tec = torch.log1p(rays[..., 8:9].clamp(min=0.0))
        fused = torch.cat([self.geo_mlp(geo), self.tec_mlp(tec)], dim=-1)
        return self.fusion(fused)


class TimeEncoder(nn.Module):

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.proj = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor]:
        doy = time[..., 0]
        hour = time[..., 1]
        periodic = torch.stack(
            [
                torch.sin(2.0 * math.pi * (doy - 1.0) / 365.25),
                torch.cos(2.0 * math.pi * (doy - 1.0) / 365.25),
                torch.sin(2.0 * math.pi * hour / 24.0),
                torch.cos(2.0 * math.pi * hour / 24.0),
            ],
            dim=-1,
        )
        emb = self.proj(periodic).unsqueeze(1)
        time_token = self.token.expand(time.shape[0], -1, -1) + emb
        return time_token, emb


class F107Encoder(nn.Module):

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.proj = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, f107: Tensor) -> tuple[Tensor, Tensor]:
        x = f107.reshape(f107.shape[0]).float()
        u = ((x - F107_MIN) / (F107_MAX - F107_MIN)).clamp(0.0, 1.0)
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


def coarse_node_xyz(query_grid: int) -> Tensor:
    x = torch.linspace(0.0, X_MAX_KM, query_grid)
    y = torch.linspace(0.0, Y_MAX_KM, query_grid)
    z = torch.linspace(0.0, Z_MAX_KM, query_grid)
    xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1)


class TEC2EDPModel(nn.Module):

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.1,
        ray_self_depth: int = 2,
        cross_depth: int = 8,
        query_grid: int = QUERY_GRID,
        out_grid: tuple = OUT_GRID,
        num_freqs: int = 6,
        log_ne_clamp: float = LOG_NE_CLAMP,
    ):
        super().__init__()
        self.query_grid = query_grid
        self.out_grid = out_grid
        self.embed_dim = embed_dim
        self.log_ne_clamp = log_ne_clamp

        self.ray_encoder = RayEncoder(embed_dim=embed_dim, num_freqs=num_freqs)
        self.time_encoder = TimeEncoder(embed_dim=embed_dim)
        self.f107_encoder = F107Encoder(embed_dim=embed_dim)

        self.ray_blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=None,
                    drop_path=0.0,
                    qk_norm=False,
                )
                for _ in range(ray_self_depth)
            ]
        )
        self.ray_norm = nn.LayerNorm(embed_dim)

        self.query_embed = nn.Parameter(
            torch.randn(query_grid, query_grid, query_grid, embed_dim) * 0.02
        )
        xyz = coarse_node_xyz(query_grid)
        extent = torch.tensor([X_MAX_KM, Y_MAX_KM, Z_MAX_KM])
        xyz_n = (xyz / extent.clamp(min=1e-6) * 2.0 - 1.0).clamp(-1.0, 1.0)
        self.register_buffer("query_xyz_n", xyz_n, persistent=False)
        self.query_fourier = FourierEncode(in_dim=3, num_freqs=num_freqs, include_input=True)
        self.query_pos_proj = nn.Sequential(
            nn.Linear(self.query_fourier.out_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.voxel_blocks = nn.ModuleList(
            [
                VoxelFusionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path,
                    init_values=1e-2,
                )
                for _ in range(cross_depth)
            ]
        )
        self.voxel_norm = nn.LayerNorm(embed_dim)

        self.dpt3d_head = DPT3DHead(
            dim_in=embed_dim,
            query_grid=query_grid,
            out_grid=out_grid,
            features=[128, 64],
            upsample_sizes=(
                ((50, 50, 50), (100, 100, 100))
                if out_grid == (100, 100, 100) and query_grid == 10
                else (out_grid,)
            ),
        )

    def _voxel_queries(self, batch: int) -> Tensor:
        G = self.query_grid
        pos = self.query_pos_proj(self.query_fourier(self.query_xyz_n))
        q = self.query_embed + pos
        return q.view(1, G ** 3, self.embed_dim).expand(batch, -1, -1)

    def forward(self, rays: Tensor, time: Tensor, f107: Tensor, mask: Tensor) -> Tensor:
        B, N, _ = rays.shape
        ray_tokens = self.ray_encoder(rays)
        time_token, time_bias = self.time_encoder(time)
        f107_token, f107_bias = self.f107_encoder(f107)
        ray_tokens = ray_tokens + time_bias + f107_bias

        tokens = torch.cat([time_token, f107_token, ray_tokens], dim=1)
        cond_valid = torch.zeros(B, 2, dtype=torch.bool, device=mask.device)
        key_padding_mask = torch.cat([cond_valid, ~mask.bool()], dim=1)

        for blk in self.ray_blocks:
            tokens = blk(tokens, key_padding_mask=key_padding_mask)
        tokens = self.ray_norm(tokens)

        voxels = self._voxel_queries(B)
        for blk in self.voxel_blocks:
            voxels = blk(voxels, tokens, key_padding_mask=key_padding_mask)
        voxels = self.voxel_norm(voxels)

        feat = voxels.view(B, self.query_grid, self.query_grid, self.query_grid, self.embed_dim)
        feat = feat.permute(0, 4, 1, 2, 3).contiguous()
        log_ne = self.dpt3d_head(feat)

        return torch.exp(log_ne.float().clamp(max=self.log_ne_clamp))

try:
    from grid import N_HEIGHT
except ImportError:
    N_HEIGHT = 100

SCALE = torch.tensor(PARAM_SCALE).view(1, 5)
LN_MIN = -30.0
LN_MAX = 40.0
HEADS = ('column', 'field')


def _height_features(height: Tensor) -> Tensor:
    t = (height - 90.0) / 910.0
    feats = [t, torch.sin(torch.pi * t), torch.sin(2 * torch.pi * t),
             torch.cos(torch.pi * t), t * t]
    return torch.stack(feats, dim=-1)


class ColumnHead(nn.Module):

    def __init__(self, hidden: int = 128, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        last = 5 + 5
        for _ in range(int(depth)):
            layers += [nn.Linear(last, hidden), nn.GELU()]
            last = hidden
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.net[-1].bias.fill_(25.0)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class FieldHead(nn.Module):

    def __init__(
        self,
        n_height: int,
        width: int = 64,
        z_coarse: int = 25,
        lift_hidden: int = 256,
    ):
        super().__init__()
        self.n_height = int(n_height)
        self.z_coarse = int(z_coarse)
        self.lift_hidden = int(lift_hidden)
        w = int(width)
        lh = self.lift_hidden
        self.lift5 = nn.Sequential(
            nn.Conv2d(5, lh, 1),
            nn.GELU(),
            nn.Conv2d(lh, lh, 1),
            nn.GELU(),
            nn.Conv2d(lh, w, 1),
            nn.GELU(),
        )
        self.h_proj = nn.Linear(5, w)
        self.fuse0 = FeatureFusionBlock3D(w, w)
        self.up1 = nn.ConvTranspose3d(w, w, kernel_size=(2, 1, 1), stride=(2, 1, 1))
        self.fuse1 = FeatureFusionBlock3D(w, w)
        self.up2 = nn.ConvTranspose3d(w, w, kernel_size=(2, 1, 1), stride=(2, 1, 1))
        self.fuse2 = FeatureFusionBlock3D(w, w)
        self.mix_xy = nn.Conv3d(w, w, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        nn.init.zeros_(self.mix_xy.weight)
        nn.init.zeros_(self.mix_xy.bias)
        self.to_ln = nn.Conv3d(w, 1, 1)
        nn.init.constant_(self.to_ln.bias, 25.0)
        self.register_buffer('h_coarse', torch.zeros(self.z_coarse, 5), persistent=False)
        self.z_dpt = self.z_coarse * 4

    def bind_height(self, height: Tensor) -> None:
        hf = _height_features(height.to(self.h_coarse.device))
        z = int(hf.shape[0])
        if z == self.z_coarse:
            coarse = hf
        else:
            t = torch.linspace(0, z - 1, self.z_coarse, device=hf.device)
            t0 = t.floor().long().clamp(max=z - 1)
            t1 = (t0 + 1).clamp(max=z - 1)
            a = (t - t0.float()).unsqueeze(-1)
            coarse = hf[t0] * (1.0 - a) + hf[t1] * a
        self.h_coarse = coarse.detach()

    def _dpt(self, vol: Tensor) -> Tensor:
        x = self.fuse0(vol)
        x = self.fuse1(self.up1(x))
        x = self.fuse2(self.up2(x))
        x = x + self.mix_xy(x)
        return self.to_ln(x).squeeze(1)

    def forward(self, p_norm: Tensor) -> Tensor:
        feat = self.lift5(p_norm)
        hm = self.h_proj(self.h_coarse).permute(1, 0).reshape(1, -1, self.z_coarse, 1, 1)
        vol = feat.unsqueeze(2) + hm
        if torch.is_grad_enabled() and vol.requires_grad:
            return checkpoint(self._dpt, vol, use_reentrant=False)
        return self._dpt(vol)


class ProfileDecoder(nn.Module):

    def __init__(
        self,
        hidden: int = 128,
        depth: int = 3,
        head: str = 'field',
        n_height: int = N_HEIGHT,
        field_width: int = 64,
        lift_hidden: int = 256,
    ):
        super().__init__()
        self.n_height = int(n_height)
        self.field_width = int(field_width)
        self.lift_hidden = int(lift_hidden)
        self.hidden = int(hidden)
        self.depth = int(depth)
        self.column = ColumnHead(hidden=hidden, depth=depth)
        self.field = FieldHead(
            self.n_height, width=self.field_width, lift_hidden=self.lift_hidden,
        )
        self.register_buffer('scale', SCALE.clone())
        self.register_buffer('h_feats', torch.zeros(1, 5), persistent=False)
        self.set_head(head)

    def set_head(self, head: str) -> 'ProfileDecoder':
        head = str(head).strip().lower()
        if head not in HEADS:
            raise ValueError(f'head 只能是 {HEADS}，收到 {head!r}')
        self.head = head
        return self

    def head_parameters(self):
        if self.head == 'field':
            return self.field.parameters()
        return self.column.parameters()

    def bind_height(self, height: Tensor) -> None:
        self.h_feats = _height_features(height.to(self.scale.device)).detach()
        self.n_height = int(self.h_feats.shape[0])
        self.field.bind_height(height)

    def column_ln(self, params: Tensor) -> Tensor:
        p = (params - 0.0) / self.scale
        p = p.unsqueeze(1).expand(-1, self.h_feats.shape[0], -1)
        x = torch.cat([p, self.h_feats.unsqueeze(0).expand(params.shape[0], -1, -1)], dim=-1)
        out = self.column(x).squeeze(-1)
        return out.clamp(LN_MIN, LN_MAX)

    def field_ln(self, params: Tensor, size=None) -> Tensor:
        p = params / self.scale.view(1, 5, 1, 1)
        ln = self.field(p)
        if size is None:
            size = (int(self.h_feats.shape[0]), int(params.shape[-2]), int(params.shape[-1]))
        z, h, w = (int(v) for v in size)
        if tuple(ln.shape[1:]) != (z, h, w):
            ln = F.interpolate(
                ln.unsqueeze(1), size=(z, h, w), mode='trilinear', align_corners=True,
            ).squeeze(1)
        return ln.permute(0, 2, 3, 1).contiguous().clamp(LN_MIN, LN_MAX)

    def volume_ln(self, params: Tensor, chunk: int = 4000, size=None) -> Tensor:
        if self.head == 'field':
            return self.field_ln(params, size=size)
        b, c, n, _ = params.shape
        out = torch.empty(b, n, n, self.h_feats.shape[0], device=params.device, dtype=params.dtype)
        for bi in range(b):
            flat = params[bi].reshape(c, -1).permute(1, 0)
            for s in range(0, flat.shape[0], chunk):
                ln = self.column_ln(flat[s:s + chunk])
                out[bi].reshape(-1, out.shape[-1])[s:s + chunk] = ln
        return out.clamp(LN_MIN, LN_MAX)

    def decode_nodes(self, params: Tensor, ii: Tensor, jj: Tensor, chunk: int = 8192) -> Tensor:
        if self.head == 'field':
            ln = self.field_ln(params)
            b = torch.arange(params.shape[0], device=params.device).unsqueeze(1)
            return ln[b, ii, jj]
        b = torch.arange(params.shape[0], device=params.device).unsqueeze(1)
        pn = params[b, :, ii, jj]
        flat = pn.reshape(-1, 5)
        outs = []
        use_ckpt = torch.is_grad_enabled() and flat.requires_grad
        for s in range(0, flat.shape[0], chunk):
            piece = flat[s:s + chunk]
            if use_ckpt:
                outs.append(checkpoint(self.column_ln, piece, use_reentrant=False))
            else:
                outs.append(self.column_ln(piece))
        return torch.cat(outs, dim=0).reshape(params.shape[0], ii.shape[1], -1)

    def decode_points(self, params: Tensor, idx: Tensor, lon: Tensor, lat: Tensor,
                      n_grid: int) -> Tensor:
        from grid import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN
        n = n_grid - 1
        x = ((lon - LON_MIN) / (LON_MAX - LON_MIN) * n).clamp(0, n)
        y = ((lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * n).clamp(0, n)
        x0 = x.floor().long()
        y0 = y.floor().long()
        x1 = (x0 + 1).clamp(max=n)
        y1 = (y0 + 1).clamp(max=n)
        wx = (x - x0.float()).unsqueeze(-1)
        wy = (y - y0.float()).unsqueeze(-1)

        if self.head == 'field':
            ln = self.field_ln(params)

            def at_ln(ix, iy):
                return ln[idx, ix, iy]

            return (at_ln(x0, y0) * (1 - wx) * (1 - wy) + at_ln(x1, y0) * wx * (1 - wy)
                    + at_ln(x0, y1) * (1 - wx) * wy + at_ln(x1, y1) * wx * wy)

        def at(ix, iy):
            return params[idx, :, ix, iy]

        pn = (at(x0, y0) * (1 - wx) * (1 - wy) + at(x1, y0) * wx * (1 - wy)
              + at(x0, y1) * (1 - wx) * wy + at(x1, y1) * wx * wy)
        return self.column_ln(pn)

    def decode_volume(self, params: Tensor, chunk: int = 4000) -> Tensor:
        return self.volume_ln(params, chunk=chunk).exp()


def _remap_legacy_keys(blob: dict) -> dict:
    out = {}
    for k, v in blob.items():
        if k.startswith('mlp.'):
            out['column.net.' + k[4:]] = v
        else:
            out[k] = v
    return out


def _load_pt(path: str, device):
    if not path or not os.path.isfile(path):
        return None
    return torch.load(path, map_location=device, weights_only=False)


def resolve_head_files(path: str) -> tuple[str, str]:
    path = os.path.abspath(path)
    if os.path.isdir(path):
        root = path
        column_pt = os.path.join(root, 'best.pt')
    else:
        root = os.path.dirname(path)
        column_pt = path
        base = os.path.basename(root).lower()
        if base in HEADS:
            root = os.path.dirname(root)
            legacy = os.path.join(root, 'best.pt')
            if os.path.isfile(legacy):
                column_pt = legacy
    field_pt = os.path.join(root, 'field', 'best.pt')
    alt_col = os.path.join(root, 'column', 'best.pt')
    if os.path.isfile(alt_col):
        column_pt = alt_col
    if not os.path.isfile(column_pt):
        column_pt = ''
    if not os.path.isfile(field_pt):
        field_pt = ''
    return column_pt, field_pt


def _module_blob(blob: dict, prefix: str) -> dict:
    p = prefix if prefix.endswith('.') else prefix + '.'
    return {k[len(p):]: v for k, v in blob.items() if k.startswith(p)}


def load_decoder(path: str, device, height: Tensor, head: str = '') -> ProfileDecoder:
    column_pt, field_pt = resolve_head_files(path)
    col_state = _load_pt(column_pt, device)
    field_state = _load_pt(field_pt, device)
    if col_state is None and field_state is None:
        raise FileNotFoundError(f'没有解码器权重: {path}')

    n_h = int(height.numel()) if torch.is_tensor(height) else int(N_HEIGHT)
    hidden = 128
    depth = 3
    field_width = 64
    lift_hidden = 256
    n_height = n_h
    if col_state is not None:
        hidden = int(col_state.get('hidden', hidden))
        depth = int(col_state.get('depth', depth))
    if field_state is not None:
        hidden = int(field_state.get('hidden', hidden))
        depth = int(field_state.get('depth', depth))
        field_width = int(field_state.get('field_width', field_width))
        lift_hidden = int(field_state.get('lift_hidden', lift_hidden))
        n_height = int(field_state.get('n_height', n_height))

    want = str(head or '').strip().lower()
    if want not in HEADS:
        want = 'field' if field_state is not None else 'column'
    if want == 'field' and field_state is None:
        want = 'column'

    dec = ProfileDecoder(
        hidden=hidden, depth=depth, head=want,
        n_height=n_height, field_width=field_width, lift_hidden=lift_hidden,
    ).to(device)

    if col_state is not None:
        blob = _remap_legacy_keys(col_state['dec'])
        col_blob = _module_blob(blob, 'column')
        if not col_blob:
            col_blob = {'net.' + k: v for k, v in _module_blob(col_state['dec'], 'mlp').items()}
        dec.column.load_state_dict(col_blob, strict=True)

    if field_state is not None:
        blob = field_state['dec']
        field_blob = _module_blob(blob, 'field') or blob
        dec.field.load_state_dict(field_blob, strict=True)

    dec.set_head(want)
    dec.eval()
    dec.bind_height(height)
    for p in dec.parameters():
        p.requires_grad_(False)
    return dec
