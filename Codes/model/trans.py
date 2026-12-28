from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
LIB = os.path.join(PKG, 'lib')
for _p in (LIB, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from dec import FeatureFusionBlock3D, TEC2EDPModel
from grid import HEIGHT_MIN_KM, N_NODES, Z_MAX_KM

def _cast_like(t: Tensor, ref: Tensor) -> Tensor:
    if t.dtype != ref.dtype and ref.dtype in (torch.float16, torch.bfloat16):
        return t.to(dtype=ref.dtype)
    return t


def _fuse(block: FeatureFusionBlock3D, x: Tensor) -> Tensor:
    x = block.out_conv(x)
    res = block.res
    out = res.activation(x)
    out = res.conv1(out)
    out = _cast_like(res.norm1(out), x)
    out = res.activation(out)
    out = res.conv2(out)
    out = _cast_like(res.norm2(out), x)
    return out + x


class ParamDPTHead(nn.Module):

    def __init__(self, dim_in: int, query_grid: int = 10, out_hw: int = 100):
        super().__init__()
        if int(query_grid) != 10 or int(out_hw) != 100:
            raise ValueError(f'这个头只做 10³ → 100²，得到 query={query_grid} out={out_hw}')
        self.up1 = nn.ConvTranspose3d(dim_in, 128, kernel_size=5, stride=5, padding=0)
        self.fuse1 = FeatureFusionBlock3D(128, 128)
        self.up2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2, padding=0)
        self.fuse2 = FeatureFusionBlock3D(64, 64)

        self.mix_xy = nn.Conv3d(64, 64, kernel_size=(3, 3, 1), padding=(1, 1, 0))
        nn.init.zeros_(self.mix_xy.weight)
        nn.init.zeros_(self.mix_xy.bias)
        self.to_param = nn.Conv3d(64, 5, kernel_size=(1, 1, out_hw))
        nn.init.zeros_(self.to_param.weight)
        with torch.no_grad():

            self.to_param.bias.copy_(torch.tensor([5.0, -0.98, 60.0, 40.0, 1.0]))

    def _reduce_height(self, x: Tensor) -> Tensor:
        weight = self.to_param.weight.reshape(5, 64, 100)
        out = torch.einsum('bchwz,ocz->bohw', x, weight)
        return out + self.to_param.bias.view(1, 5, 1, 1)

    def _to_map(self, x: Tensor) -> Tensor:
        x = self.up2(x)

        if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] < 7:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        x = _fuse(self.fuse2, x)
        x = x + self.mix_xy(x)
        return self._reduce_height(x)

    def forward(self, feat: Tensor) -> Tensor:
        x = _fuse(self.fuse1, self.up1(feat))


        if torch.is_grad_enabled() and x.requires_grad and x.shape[0] > 4:
            raw = checkpoint(self._to_map, x, use_reentrant=False, preserve_rng_state=False)
        else:
            raw = self._to_map(x)
        fo = torch.nn.functional.softplus(raw[:, 0]) + 1.0
        hm = 150.0 + 550.0 * torch.sigmoid(raw[:, 1])
        b0 = torch.nn.functional.softplus(raw[:, 2]) + 20.0
        h0 = torch.nn.functional.softplus(raw[:, 3]) + 10.0
        foe = torch.nn.functional.softplus(raw[:, 4])
        return torch.stack((fo, hm, b0, h0, foe), dim=1)

FOF2_PER_M3 = 1.0 / 1.24e10
LOG_NE_CLAMP = 40.0


class PeakMapHead(nn.Module):

    def __init__(self, dim_in: int, target: str, query_grid: int = 10, out_hw: int = N_NODES):
        super().__init__()
        if target not in ('hm', 'fo'):
            raise ValueError(target)
        self.target = target
        self.query_grid = query_grid
        self.out_hw = out_hw
        self.lift = nn.Sequential(
            nn.Conv3d(dim_in, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(64, 32, kernel_size=1),
            nn.GELU(),
        )
        self.to_level = nn.Conv3d(32, 1, kernel_size=1)
        if target == 'fo':
            nn.init.zeros_(self.to_level.weight)
            nn.init.constant_(self.to_level.bias, 25.0)
        level = HEIGHT_MIN_KM + torch.linspace(0.0, Z_MAX_KM, query_grid)
        self.register_buffer('level_km', level)

    def forward(self, feat: Tensor) -> Tensor:
        x = self.lift(feat)
        x = F.interpolate(
            x,
            size=(self.out_hw, self.out_hw, self.query_grid),
            mode='trilinear',
            align_corners=True,
        )
        level = self.to_level(x).squeeze(1)
        if self.target == 'hm':
            weight = torch.softmax(level, dim=-1)
            return (weight * self.level_km.view(1, 1, 1, -1)).sum(dim=-1)
        ne = torch.exp(level.float().clamp(max=LOG_NE_CLAMP))
        nm = ne.amax(dim=-1).clamp(min=1e-12)
        return torch.sqrt(nm * FOF2_PER_M3)


class TEC2MapModel(nn.Module):

    def __init__(self, target: str):
        super().__init__()
        if target not in ('hm', 'fo'):
            raise ValueError(target)
        self.target = target
        trunk = TEC2EDPModel()
        self.ray_encoder = trunk.ray_encoder
        self.time_encoder = trunk.time_encoder
        self.f107_encoder = trunk.f107_encoder
        self.ray_blocks = trunk.ray_blocks
        self.ray_norm = trunk.ray_norm
        self.query_embed = trunk.query_embed
        self.query_fourier = trunk.query_fourier
        self.query_pos_proj = trunk.query_pos_proj
        self.voxel_blocks = trunk.voxel_blocks
        self.voxel_norm = trunk.voxel_norm
        self.query_grid = trunk.query_grid
        self.embed_dim = trunk.embed_dim
        self.register_buffer('query_xyz_n', trunk.query_xyz_n, persistent=False)
        self.head = PeakMapHead(self.embed_dim, target, query_grid=self.query_grid)

    def encode(self, rays: Tensor, time: Tensor, f107: Tensor, mask: Tensor) -> Tensor:
        batch = rays.shape[0]
        ray_tokens = self.ray_encoder(rays)
        time_token, time_bias = self.time_encoder(time)
        f107_token, f107_bias = self.f107_encoder(f107)
        ray_tokens = ray_tokens + time_bias + f107_bias
        tokens = torch.cat([time_token, f107_token, ray_tokens], dim=1)
        cond_valid = torch.zeros(batch, 2, dtype=torch.bool, device=mask.device)
        key_padding_mask = torch.cat([cond_valid, ~mask.bool()], dim=1)
        for blk in self.ray_blocks:
            tokens = blk(tokens, key_padding_mask=key_padding_mask)
        tokens = self.ray_norm(tokens)
        pos = self.query_pos_proj(self.query_fourier(self.query_xyz_n))
        voxels = (self.query_embed + pos).view(1, -1, self.embed_dim).expand(batch, -1, -1)
        for blk in self.voxel_blocks:
            voxels = blk(voxels, tokens, key_padding_mask=key_padding_mask)
        voxels = self.voxel_norm(voxels)
        grid = self.query_grid
        feat = voxels.view(batch, grid, grid, grid, self.embed_dim)
        return feat.permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, rays: Tensor, time: Tensor, f107: Tensor, mask: Tensor) -> Tensor:
        return self.head(self.encode(rays, time, f107, mask))

class TEC2Params(nn.Module):

    def __init__(self):
        super().__init__()
        self.front = TEC2MapModel('hm')
        self.front.head = nn.Identity()
        self.head = ParamDPTHead(
            self.front.embed_dim, query_grid=self.front.query_grid, out_hw=N_NODES,
        )

    def forward(self, rays: Tensor, time: Tensor, f107: Tensor, mask: Tensor) -> Tensor:
        return self.head(self.front.encode(rays, time, f107, mask))
