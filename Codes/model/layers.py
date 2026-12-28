from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
LIB = os.path.join(PKG, 'lib')
for _p in (LIB, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from typing import Callable, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    output = x * random_tensor
    return output


class DropPath(nn.Module):

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: Union[float, Tensor] = 1e-5, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

class FourierEncode(nn.Module):

    def __init__(self, in_dim: int, num_freqs: int = 6, include_input: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.num_freqs = num_freqs
        self.include_input = include_input
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * torch.pi
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        extra = 2 * self.num_freqs
        return self.in_dim * ((1 + extra) if self.include_input else extra)

    def forward(self, x: Tensor) -> Tensor:

        encoded = [x] if self.include_input else []
        x_f = x.unsqueeze(-1) * self.freqs
        encoded.append(torch.sin(x_f).flatten(-2))
        encoded.append(torch.cos(x_f).flatten(-2))
        return torch.cat(encoded, dim=-1)

class Attention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(self, x: Tensor, pos=None, key_padding_mask=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)


        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = _padding_to_attn_mask(key_padding_mask, q.dtype)

        drop = self.attn_drop.p if self.training else 0.0
        if self.fused_attn:
            x = _sdpa(q, k, v, attn_mask, drop)
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def _sdpa_once(q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor) -> Tensor:
    mask = None if attn_mask.numel() == 0 else attn_mask
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)


_SCORE_BUDGET = 2 * 1024 * 1024 * 1024


def _sdpa(q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor | None, dropout_p: float) -> Tensor:
    q_len = int(q.shape[-2])
    low_mem = (
        q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] < 7
        and dropout_p == 0.0
        and torch.is_grad_enabled()
        and (q.requires_grad or k.requires_grad or v.requires_grad)
    )
    if not low_mem:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
        )
    b = int(q.shape[0])
    heads = int(q.shape[1])
    k_len = max(1, int(k.shape[-2]))
    bytes_per_query = b * heads * k_len * 4
    chunk = max(1, _SCORE_BUDGET // bytes_per_query)
    holder = q.new_empty(0) if attn_mask is None else attn_mask
    if chunk >= q_len:
        return checkpoint(
            _sdpa_once, q.contiguous(), k, v, holder,
            use_reentrant=False, preserve_rng_state=False,
        )
    parts = []
    for q_part in q.split(chunk, dim=-2):
        parts.append(checkpoint(
            _sdpa_once, q_part.contiguous(), k, v, holder,
            use_reentrant=False, preserve_rng_state=False,
        ))
    return torch.cat(parts, dim=-2)


def _padding_to_attn_mask(key_padding_mask: Tensor, dtype: torch.dtype) -> Tensor:
    attn_mask = torch.zeros_like(key_padding_mask, dtype=dtype)
    attn_mask = attn_mask.masked_fill(key_padding_mask, float("-inf"))
    return attn_mask[:, None, None, :]


class CrossAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        fused_attn: bool = True,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query: Tensor, kv: Tensor, key_padding_mask=None) -> Tensor:
        B, Q, C = query.shape
        N = kv.shape[1]
        q = self.q_proj(query).reshape(B, Q, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.kv_proj(kv)
            .reshape(B, N, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = _padding_to_attn_mask(key_padding_mask, q.dtype)

        drop = self.attn_drop.p if self.training else 0.0
        if self.fused_attn:
            x = _sdpa(q, k, v, attn_mask, drop)
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, Q, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Block(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = Attention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        qk_norm: bool = False,
        fused_attn: bool = True,
        rope=None,
    ) -> None:
        super().__init__()

        self.norm1 = norm_layer(dim)

        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            qk_norm=qk_norm,
            fused_attn=fused_attn,
            rope=rope,
        )

        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = ffn_layer(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop, bias=ffn_bias
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.sample_drop_ratio = drop_path

    def forward(self, x: Tensor, pos=None, key_padding_mask=None) -> Tensor:
        def attn_residual_func(x: Tensor, pos=None, key_padding_mask=None) -> Tensor:
            return self.ls1(self.attn(self.norm1(x), pos=pos, key_padding_mask=key_padding_mask))

        def ffn_residual_func(x: Tensor) -> Tensor:
            return self.ls2(self.mlp(self.norm2(x)))

        if self.training and self.sample_drop_ratio > 0.1:

            x = drop_add_residual_stochastic_depth(
                x, pos=pos, key_padding_mask=key_padding_mask,
                residual_func=attn_residual_func, sample_drop_ratio=self.sample_drop_ratio
            )
            x = drop_add_residual_stochastic_depth(
                x, residual_func=ffn_residual_func, sample_drop_ratio=self.sample_drop_ratio
            )
        elif self.training and self.sample_drop_ratio > 0.0:
            x = x + self.drop_path1(attn_residual_func(x, pos=pos, key_padding_mask=key_padding_mask))
            x = x + self.drop_path2(ffn_residual_func(x))
        else:
            x = x + attn_residual_func(x, pos=pos, key_padding_mask=key_padding_mask)
            x = x + ffn_residual_func(x)
        return x


def drop_add_residual_stochastic_depth(
    x: Tensor, residual_func: Callable[[Tensor], Tensor], sample_drop_ratio: float = 0.0, pos=None,
    key_padding_mask=None,
) -> Tensor:

    b, n, d = x.shape
    sample_subset_size = max(int(b * (1 - sample_drop_ratio)), 1)
    brange = (torch.randperm(b, device=x.device))[:sample_subset_size]
    x_subset = x[brange]


    if pos is not None:

        pos = pos[brange]
    if key_padding_mask is not None:
        key_padding_mask = key_padding_mask[brange]
    if pos is not None or key_padding_mask is not None:
        residual = residual_func(x_subset, pos=pos, key_padding_mask=key_padding_mask)
    else:
        residual = residual_func(x_subset)

    x_flat = x.flatten(1)
    residual = residual.flatten(1)

    residual_scale_factor = b / sample_subset_size


    x_plus_residual = torch.index_add(x_flat, 0, brange, residual.to(dtype=x.dtype), alpha=residual_scale_factor)
    return x_plus_residual.view_as(x)

class CrossAttentionBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        init_values: float = 1e-2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = CrossAttention(
            dim, num_heads=num_heads, attn_drop=dropout, proj_drop=dropout
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        query: Tensor,
        kv: Tensor,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        attn_out = self.attn(self.norm_q(query), self.norm_kv(kv), key_padding_mask=key_padding_mask)
        x = query + self.drop_path1(self.ls1(attn_out))
        x = x + self.drop_path2(self.ls2(self.ffn(self.norm_ffn(x))))
        return x


class VoxelFusionBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.1,
        init_values: float = 1e-2,
    ):
        super().__init__()
        self.self_attn = Block(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            init_values=init_values,
            drop_path=drop_path,
            qk_norm=False,
        )
        self.cross_attn = CrossAttentionBlock(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            init_values=init_values,
        )

    def forward(self, voxels: Tensor, kv: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        voxels = self.self_attn(voxels)
        voxels = self.cross_attn(voxels, kv, key_padding_mask=key_padding_mask)
        return voxels
