#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause

"""Cross-attention modules for fusing image features with proprioceptive info."""

import math
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_positional_encoding_3d(
    channels: int, D: int, H: int, W: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Compute 3D positional encoding for given spatial dimensions.

    This code is adapted from: https://github.com/tatp22/multidim-positional-encoding

    Args:
        channels: Number of channels for the encoding.
        D, H, W: Spatial dimensions (depth, height, width).
        device: Device to create tensor on.
        dtype: Data type for the encoding tensor.

    Returns:
        Positional encoding tensor of shape (1, channels, D, H, W).
    """
    org_channels = channels
    channels = int(math.ceil(channels / 6) * 2)
    if channels % 2:
        channels += 1
    inv_freq = 1.0 / (10000 ** (torch.arange(0, channels, 2, device=device).float() / channels))

    def get_emb(sin_inp: torch.Tensor) -> torch.Tensor:
        emb = torch.stack((sin_inp.sin(), sin_inp.cos()), dim=-1)
        return torch.flatten(emb, -2, -1)

    pos_x = torch.arange(D, device=device, dtype=inv_freq.dtype)
    pos_y = torch.arange(H, device=device, dtype=inv_freq.dtype)
    pos_z = torch.arange(W, device=device, dtype=inv_freq.dtype)
    sin_inp_x = torch.einsum("i,j->ij", pos_x, inv_freq)
    sin_inp_y = torch.einsum("i,j->ij", pos_y, inv_freq)
    sin_inp_z = torch.einsum("i,j->ij", pos_z, inv_freq)
    emb_x = get_emb(sin_inp_x).unsqueeze(1).unsqueeze(1)
    emb_y = get_emb(sin_inp_y).unsqueeze(1)
    emb_z = get_emb(sin_inp_z)
    emb = torch.zeros((D, H, W, channels * 3), device=device, dtype=dtype)
    emb[:, :, :, :channels] = emb_x
    emb[:, :, :, channels : 2 * channels] = emb_y
    emb[:, :, :, 2 * channels :] = emb_z

    # Convert from (D, H, W, ch) to (1, ch, D, H, W) format (channel-first with batch dim)
    enc = emb[None, :, :, :, :org_channels]  # (1, D, H, W, org_channels)
    enc = enc.permute(0, 4, 1, 2, 3)  # (1, org_channels, D, H, W)
    return enc


class _CrossAttentionFuseBase(nn.Module):
    """Common image-token pipeline shared by the single-query and near/far fuse modules.

    Holds everything up to (and including) the self-attention + FFN over the image tokens:
    positional encoding, `info_proj`, `norm1`/`self_attn`, `norm2`/`ffn`. Keeping these attribute
    names identical to the original `CrossAttentionFuseModule` is what lets a trained checkpoint be
    transplanted into the near/far variant without renaming a single weight.
    """

    def __init__(self, image_dim: int, info_dim: int, num_heads: int, spatial_dims: tuple) -> None:
        super().__init__()
        assert image_dim % num_heads == 0, "image_dim must be divisible by num_heads"

        expand_dim = image_dim * 2
        self.image_dim = image_dim
        self.num_heads = num_heads
        self.head_dim = image_dim // num_heads

        # Info projection: 2-layer MLP with ELU
        self.info_proj = nn.Sequential(
            nn.Linear(info_dim, expand_dim),
            nn.ELU(inplace=True),
            nn.Linear(expand_dim, image_dim),
            nn.ELU(inplace=True),
        )

        # Positional encoding
        D, H, W = spatial_dims
        pos_enc = _compute_positional_encoding_3d(image_dim, D, H, W, torch.device("cpu"), torch.float32)
        self.register_buffer("pos_encoding", pos_enc, persistent=True)

        # Self-attention sub-layer
        self.norm1 = nn.LayerNorm(image_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=image_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        # Feed-forward sub-layer
        self.norm2 = nn.LayerNorm(image_dim)
        self.ffn = nn.Sequential(
            nn.Linear(image_dim, expand_dim),
            nn.ELU(inplace=True),
            nn.Linear(expand_dim, image_dim),
            nn.ELU(inplace=True),
        )

    def _encode_tokens(self, img: Union[torch.Tensor, List[torch.Tensor]]):
        """Pad/stack, add the 3D positional encoding and run self-attention + FFN.

        Returns:
            `(x, key_mask)` with `x` of shape `(B, D*H*W, C)`.
        """
        # 1. pad & stack if list, or handle 5D tensor directly
        mask: torch.Tensor | None = None
        if isinstance(img, list):
            views = img
            B, C = views[0].shape[:2]
            H_max = max(v.shape[2] for v in views)
            W_max = max(v.shape[3] for v in views)
            padded, masks = [], []
            for v in views:
                _, _, h, w = v.shape
                pad = (0, W_max - w, 0, H_max - h)
                vp = F.pad(v, pad)
                padded.append(vp)
                m = torch.zeros((B, h, w), dtype=torch.bool, device=v.device)
                masks.append(F.pad(m, pad, value=True))
            feats = torch.stack(padded, dim=2)  # (B,C,D,H_max,W_max)
            mask = torch.stack(masks, dim=1)  # (B,D,H_max,W_max)
        elif img.dim() == 5:
            # Already in (B, C, D, H, W) format
            feats = img
        else:
            # 4D tensor: (B, C, H, W) -> (B, C, 1, H, W)
            feats = img.unsqueeze(2)

        # 2. add 3D pos-embed
        B, C, D, H, W = feats.shape
        feats = feats + self.pos_encoding.to(feats.device, feats.dtype)

        # 3. flatten to (B, N, C)
        x = feats.view(B, C, D * H * W).permute(0, 2, 1)

        # 4. build padding mask
        key_mask = mask.view(B, D * H * W) if mask is not None else None

        # 5. self-attention (pre-norm + residual)
        x_norm = self.norm1(x)
        sa, _ = self.self_attn(x_norm, x_norm, x_norm, key_padding_mask=key_mask, need_weights=False)
        x = x + sa

        # 6. feed-forward (pre-norm + residual)
        x = x + self.ffn(self.norm2(x))
        return x, key_mask


class CrossAttentionFuseModule(_CrossAttentionFuseBase):
    """Cross-Attention Module for combining volumetric features with external embeddings.

    Combines self-attention over volumetric features with cross-attention using
    an external info embedding (proprioceptive information).

    Supports a list of 2D feature maps of varying spatial sizes, which are
    zero-padded, stacked along a new depth dimension, and processed with a 3D
    positional encoding. Padding positions are masked out during attention.

    Args:
        image_dim: Number of channels in the given features.
        info_dim: Dimension of the info embedding.
        num_heads: Number of attention heads.
        spatial_dims: Tuple (D, H, W) for positional encoding dimensions.
    """

    def __init__(
        self,
        image_dim: int,
        info_dim: int,
        num_heads: int,
        spatial_dims: tuple,
    ) -> None:
        super().__init__(image_dim, info_dim, num_heads, spatial_dims)

        # Cross-attention sub-layer
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=image_dim,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(
        self,
        img: Union[torch.Tensor, List[torch.Tensor]],
        info: torch.Tensor,
    ) -> torch.Tensor:
        """Process image features with proprioceptive info.

        Args:
            img: Tensor of shape (B, C, H, W) or (B, C, D, H, W), or list of Tensors [(B, C, H_i, W_i), ...]
            info: Tensor of shape (B, info_dim)

        Returns:
            Tensor of shape (B, image_dim)
        """
        x, key_mask = self._encode_tokens(img)

        # 7. cross-attention with info query
        q = self.info_proj(info).unsqueeze(1)  # (B,1,C)
        ca, _ = self.cross_attn(q, x, x, key_padding_mask=key_mask, need_weights=False)

        return ca.squeeze(1)  # (B, C)


class HeadGroupCrossAttention(nn.Module):
    """A slice of the old 4-head cross-attention: `num_heads` heads of `head_dim` each.

    The parameter layout matches a contiguous row/column slice of `nn.MultiheadAttention`
    (`in_proj_weight` rows and `out_proj` columns), so a trained 4-head layer can be split into two
    of these without changing the function when both groups receive the same query.
    """

    def __init__(self, embed_dim: int = 64, num_heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.q_proj = nn.Linear(embed_dim, inner)
        self.k_proj = nn.Linear(embed_dim, inner)
        self.v_proj = nn.Linear(embed_dim, inner)
        self.out_proj = nn.Linear(inner, embed_dim)

    def attend(
        self,
        q: torch.Tensor,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`q: (B,T,C)`, `x: (B,N,C)` -> heads `(B,T,heads*head_dim)` and weights `(B,heads,T,N)`."""
        B, T, _ = q.shape
        N = x.shape[1]
        q = self.q_proj(q).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = logits.softmax(-1)
        heads = (weights @ v).transpose(1, 2).reshape(B, T, -1)
        return heads, weights


class NearFarCrossAttentionFuseModule(_CrossAttentionFuseBase):
    """Image fusion with two query groups: the old goal query and a set of near-path tokens.

    The two groups are contiguous halves of the original 4-head cross-attention (heads 0-1 for the
    goal, heads 2-3 for the near points), so the parameter surgery is exact: with every near query
    equal to the goal query and a mean pool, `far_out + near_out` reproduces the old layer bit for
    bit. The actual initialisation is *not* the old function - the near queries carry the local path
    instead of the goal, which is the point of the change.

    Args:
        image_dim, info_dim, num_heads, spatial_dims: as in `CrossAttentionFuseModule`.
        near_num_tokens: Number of near query tokens (one per local path point).
    """

    def __init__(
        self,
        image_dim: int,
        info_dim: int,
        num_heads: int,
        spatial_dims: tuple,
        near_num_tokens: int = 5,
    ) -> None:
        super().__init__(image_dim, info_dim, num_heads, spatial_dims)
        assert num_heads % 2 == 0, "the near/far split needs an even number of heads"
        self.near_num_tokens = near_num_tokens
        group_heads = num_heads // 2
        self.far_attn = HeadGroupCrossAttention(image_dim, group_heads, self.head_dim)
        self.near_attn = HeadGroupCrossAttention(image_dim, group_heads, self.head_dim)

        inner = group_heads * self.head_dim
        self.near_pool = nn.Linear(near_num_tokens * inner, inner)
        # Mean pool at initialisation: every token contributes 1/K of the pooled representation.
        with torch.no_grad():
            self.near_pool.weight.zero_()
            eye = torch.eye(inner)
            for token in range(near_num_tokens):
                self.near_pool.weight[:, token * inner : (token + 1) * inner] = eye / near_num_tokens
            self.near_pool.bias.zero_()

    def forward(
        self,
        img: Union[torch.Tensor, List[torch.Tensor]],
        info: torch.Tensor,
        near_info: torch.Tensor,
        far_info: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process image features with the goal query and the near-path queries.

        Args:
            img: image features, as in `CrossAttentionFuseModule`.
            info: `(B, info_dim)` goal-conditioned proprioceptive vector.
            near_info: `(B, K, info_dim)` one query per local path point.
            far_info: unused here; accepted so scripted exporters can call both the split and
                unsplit modules with the same arity.

        Returns:
            Tensor of shape `(B, image_dim)` = far + near.
        """
        x, key_mask = self._encode_tokens(img)
        B = x.shape[0]

        # Far group: one goal query, exactly the old query content.
        q_far = self.info_proj(info).unsqueeze(1)
        far_heads, _ = self.far_attn.attend(q_far, x, key_mask)
        far_out = self.far_attn.out_proj(far_heads).squeeze(1)

        # Near group: one query per local path point, pooled with the learned (mean-initialised) map.
        K = near_info.shape[1]
        q_near = self.info_proj(near_info.reshape(B * K, -1)).view(B, K, -1)
        near_heads, _ = self.near_attn.attend(q_near, x, key_mask)
        pooled = self.near_pool(near_heads.reshape(B, -1))
        near_out = self.near_attn.out_proj(pooled)

        return far_out + near_out

class NearFarPathGroupCrossAttentionFuseModule(NearFarCrossAttentionFuseModule):
    """Near/far image fusion with two separate local-path query groups.

    The goal query remains the ``far_attn`` group (same 2 heads and naming as
    :class:`NearFarCrossAttentionFuseModule`).  The local-path points are split into a
    near group (first ``near_num_tokens`` points) and a far group (remaining
    ``far_num_tokens`` points), each with its own 2-head cross-attention and learned
    mean-initialised pool.  This keeps the far lookahead tokens from dominating or being
    averaged together with the resolved near-field geometry.

    Args:
        image_dim, info_dim, num_heads, spatial_dims: as in
            :class:`NearFarCrossAttentionFuseModule`.
        near_num_tokens: Number of leading local-path query tokens in the near group.
        far_num_tokens: Number of trailing local-path query tokens in the far group.
    """

    def __init__(
        self,
        image_dim: int,
        info_dim: int,
        num_heads: int,
        spatial_dims: tuple,
        near_num_tokens: int = 4,
        far_num_tokens: int = 2,
    ) -> None:
        if near_num_tokens <= 0 or far_num_tokens <= 0:
            raise ValueError("both near_num_tokens and far_num_tokens must be > 0")
        super().__init__(
            image_dim=image_dim,
            info_dim=info_dim,
            num_heads=num_heads,
            spatial_dims=spatial_dims,
            near_num_tokens=near_num_tokens,
        )
        group_heads = num_heads // 2
        inner = group_heads * self.head_dim
        self.far_num_tokens = int(far_num_tokens)
        self.far_path_attn = HeadGroupCrossAttention(image_dim, group_heads, self.head_dim)
        self.far_path_pool = nn.Linear(self.far_num_tokens * inner, inner)
        with torch.no_grad():
            self.far_path_pool.weight.zero_()
            eye = torch.eye(inner)
            for token in range(self.far_num_tokens):
                self.far_path_pool.weight[:, token * inner : (token + 1) * inner] = eye / self.far_num_tokens
            self.far_path_pool.bias.zero_()

    def forward(
        self,
        img: Union[torch.Tensor, List[torch.Tensor]],
        info: torch.Tensor,
        near_info: torch.Tensor,
        far_info: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process image with the goal query, near-path group, and far-path group."""
        x, key_mask = self._encode_tokens(img)
        B = x.shape[0]

        q_goal = self.info_proj(info).unsqueeze(1)
        goal_heads, _ = self.far_attn.attend(q_goal, x, key_mask)
        goal_out = self.far_attn.out_proj(goal_heads).squeeze(1)

        K = near_info.shape[1]
        q_near = self.info_proj(near_info.reshape(B * K, -1)).view(B, K, -1)
        near_heads, _ = self.near_attn.attend(q_near, x, key_mask)
        pooled_near = self.near_pool(near_heads.reshape(B, -1))
        near_out = self.near_attn.out_proj(pooled_near)

        far_path_out = torch.zeros_like(goal_out)
        if far_info is not None:
            Kf = far_info.shape[1]
            q_far_path = self.info_proj(far_info.reshape(B * Kf, -1)).view(B, Kf, -1)
            far_path_heads, _ = self.far_path_attn.attend(q_far_path, x, key_mask)
            pooled_far = self.far_path_pool(far_path_heads.reshape(B, -1))
            far_path_out = self.far_path_attn.out_proj(pooled_far)

        return goal_out + near_out + far_path_out


class PathContextFiLM(nn.Module):
    """FiLM conditioning of a feature vector on the raw local-path geometry.

    The path-aware actor already carries six local path points, but the probe on model_3998 /
    model_4000 shows that the 32-d ``path_embed`` encodes the path z-profile while the shared MLP
    barely turns it into action changes (matching stair z changes the embedding by ~10-18% but
    changes vx by <=0.03 m/s for r3 and <=0.18 m/s only at 0.8 m for model_4000).  Applying a
    lightweight FiLM transform directly to the fused visual feature and to the pre-MLP feature
    gives path geometry a direct, multiplicative route into the decision instead of relying on the
    path bypass being read out by the MLP.

    The last linear layer is zero-initialised, so an untrained gate is the exact identity
    (gamma=0, beta=0) and enabling it does not perturb an existing checkpoint at step 0.

    Args:
        context_dim: Flattened size of the local path context (``local_path_points * path_input_dim``).
        feature_dim: Width of the feature vector to modulate.
        hidden_dim: Width of the small conditioning MLP.
    """

    def __init__(self, context_dim: int, feature_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        if context_dim <= 0 or feature_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"PathContextFiLM dimensions must be positive, got context_dim={context_dim}, "
                f"feature_dim={feature_dim}, hidden_dim={hidden_dim}"
            )
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, 2 * feature_dim),
        )
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Return ``features * (1 + tanh(gamma(context))) + beta(context)``.

        ``gamma`` is bounded to (-1, 1) so the scale stays in (0, 2) and a gate can never flip the
        sign of a feature; ``beta`` is an unbounded additive offset. Both are zero at init.
        """
        params = self.net(context)
        gamma, beta = params.chunk(2, dim=-1)
        return features * (1.0 + torch.tanh(gamma)) + beta
